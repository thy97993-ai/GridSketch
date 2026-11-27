from __future__ import annotations

from collections.abc import Callable
import json
import re

from .intent_prompts import (
    COMMAND_RESOLUTION_RULES, command_system_prompt, command_review_system_prompt,
    intent_system_prompt, intent_review_system_prompt,
)
from .intent_stream import parse_sse_event_line, parse_sse_data_line

from .intent_errors import (
    ExplicitlyRejectedIntentError,
    InvalidIntentContractError,
    MissingConstraintsError,
    UnrecognizedIntentError,
)

PROVIDERS = {
    "DeepSeek": {
        "base_url": "https://api.deepseek.com",
        "models": ["deepseek-v4-flash", "deepseek-v4-pro"],
    },
    "Qwen / 百炼": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen3.7-plus", "qwen3.5-flash", "qwen-plus"],
    },
    "自定义 OpenAI 兼容": {
        "base_url": "",
        "models": [],
    },
}


def normalize_name(prefix: str, number: str) -> str:
    return f"{prefix}{number.strip()}"


def _normalize_command_language(text: str) -> str:
    """Normalize explicit colloquial syntax without inventing connections."""
    text = re.sub(r"(\d+)站房", r"站房\1", text)
    def station_list(match: re.Match) -> str:
        numbers = re.findall(r"\d+", match.group(1))
        return "、".join("站房" + number for number in numbers)
    text = re.sub(
        r"(?<![\dA-Za-z])(\d+(?:[、，,]\s*\d+)+)(?:这|那)?[一二两三四五六七八九十\d]+个站房",
        station_list, text,
    )
    text = re.sub(r"(?:剩下|余下)(?:的)?一个(?:留着|备用)", "一个备用", text)
    text = re.sub(r"(?:拉|拉出|引出|接出)(?:一|1)(?:路|条线路)", "引出一条支路", text)
    return text


def _extract_station_name(compact: str) -> str:
    """Read common optional station-number spellings; return empty if absent."""
    match = re.search(
        r"站房(?:[（(，,：: ]*)?(?:编号(?:为|是)?[：:]*)?(?:站房)?(\d+)",
        compact,
    )
    return normalize_name("站房", match.group(1)) if match else ""


def _equipment_count(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    digits = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if value == "十":
        return 10
    if "十" in value:
        left, right = value.split("十", 1)
        tens = digits.get(left, 1) if left else 1
        units = digits.get(right, 0) if right else 0
        return tens * 10 + units
    return digits.get(value)


def _station_role(value: object) -> str:
    normalized = str(value or "").strip().lower()
    aliases = {
        "entry": "entry",
        "incoming": "entry",
        "in": "entry",
        "进线": "entry",
        "进线间隔": "entry",
        "exit": "exit",
        "outgoing": "exit",
        "out": "exit",
        "出线": "exit",
        "出线间隔": "exit",
        "spare": "spare",
        "reserve": "spare",
        "备用": "spare",
        "备用间隔": "spare",
        "branch": "branch",
        "feeder": "branch",
        "分支": "branch",
        "馈线": "branch",
        "through": "through",
        "贯通": "through",
    }
    if not normalized:
        return ""
    if normalized not in aliases:
        raise ValueError(f"不支持的站房间隔角色：{value}")
    return aliases[normalized]


EQUIPMENT_LABEL_PATTERN = r"(?:负荷开关|隔离开关|断路器|刀闸|配变|变压器|开关)"
ADD_VERB_PATTERN = r"(?:新增|增加|串入|插入|新建|建一个|建一座|加(?:一|1)(?:个|台|座))"
DELETE_VERB_PATTERN = r"(?:删除|移除|删掉|拆除)"
DEVICE_TYPES = {"switch", "load_switch", "breaker", "disconnector", "transformer"}


def _normalize_delete_target(value: str) -> str:
    target = re.sub(r"\s+", "", value).strip("，,、；;。")
    if target.startswith("隔离开关"):
        return "刀闸" + target.removeprefix("隔离开关")
    if target.startswith("变压器"):
        return "配变" + target.removeprefix("变压器")
    if target.startswith("厂站"):
        return "站房" + target.removeprefix("厂站")
    return target


def _reject_negated_edit(compact: str) -> None:
    # File names are context. A veto in the instruction itself takes precedence
    # over both verb-first and object-first edit candidates.
    compact = re.sub(r"《[^《》]+\.svg》", "", compact, flags=re.IGNORECASE)
    if re.search(
        rf"(?:不要|别|禁止|不允许|不需要|无需|不用|不再|暂不)"
        rf"[^，,；;。！？!?]*?(?:{DELETE_VERB_PATTERN}|{ADD_VERB_PATTERN})",
        compact,
    ):
        raise ExplicitlyRejectedIntentError(
            "指令包含否定或相互冲突的增删要求，未生成编辑操作。请只保留本次需要执行的操作。"
        )


def local_parse_command(text: str) -> dict[str, object]:
    """Classify only commands that are deterministic enough for a local candidate.

    A configured model still reviews actionable candidates.  Ordinary questions
    deliberately return ``chat`` so that words such as “删除” in an explanation
    do not mutate the drawing.
    """
    text = _normalize_command_language(text)
    compact = re.sub(r"\s+", "", text.strip())
    if re.search(r"怎么|怎样|如何|为什么|是否|能否|能不能|可不可以|吗[？?。]?$", compact):
        return {"action": "chat"}
    # File references are context, never graph targets (not even EXAMPLE-B).
    sources = re.findall(r"《([^《》]+\.svg)》", compact, flags=re.IGNORECASE)
    compact = re.sub(r"《[^《》]+\.svg》", "", compact, flags=re.IGNORECASE)
    _reject_negated_edit(compact)
    compact = re.sub(r"^(?:测试)?任务\s*\d+[：:]\s*", "", compact)
    compact = re.sub(rf"^(?:针对|基于|对于|在)[^，,；;。]+[，,]\s*(?=(?:请帮我|帮我|请)?(?:{DELETE_VERB_PATTERN}|把|将))", "", compact)
    # Match the delete clause, not a trailing reconnection instruction. This
    # keeps surviving devices out of the target list for either word order.
    target_clause = re.split(r"[；;。]|同时|并将|然后|[，,](?:将|把|并)", compact, maxsplit=1)[0].rstrip("，,")
    delete_imperative = bool(
        re.match(rf"^(?:请帮我|帮我|请)?{DELETE_VERB_PATTERN}", target_clause)
        or re.match(rf"^(?:请帮我|帮我|请)?(?:把|将).+{DELETE_VERB_PATTERN}(?:掉)?$", target_clause)
    )
    if delete_imperative:
        # Only the delete clause defines roots; subsequent connection clauses
        # may name surviving equipment and must not become deletion targets.
        target_pattern = (
            r"(?:隔离开关|断路器|负荷开关|开关|刀闸|配变|变压器|"
            r"站房|厂站|用户|母线)(?:[A-Za-z]+|\d+)"
            r"|SUB\d+(?:_[^，,、；;。和]+)?"
            r"|LINE\d+"
            r"|TMP[_A-Za-z0-9-]+"
        )
        targets = [
            _normalize_delete_target(item)
            for item in re.findall(target_pattern, target_clause, flags=re.IGNORECASE)
        ]
        targets = list(dict.fromkeys(item for item in targets if item))
        if not targets and re.search(r"(?:这个|该|当前|选中)(?:站房|厂站|图元|设备)?", compact):
            targets = ["选中图元"]
        if not targets:
            raise MissingConstraintsError(["需要删除的图元名称、ObjectID 或 SVG ID"])
        command = {"action": "delete", "targets": targets}
        if sources:
            if len(set(sources)) != 1:
                raise MissingConstraintsError(["本次删除所针对的唯一 SVG 文件"])
            command["source_name"] = sources[0]
        if re.search(r"(?:直接|重新|恢复|保持)(?:连接|连通)|(?:两侧|两端).*(?:连接|连通)", compact):
            if re.search(r"不要|不应|禁止|不再|无需|不连|不直接", compact):
                raise MissingConstraintsError(["删除后的连接要求存在否定或冲突，请明确是否需要两侧直连"])
            command["reconnect"] = "required"
        return command
    if re.search(ADD_VERB_PATTERN, compact) or re.search(r"(?:支路|分支).*(?:配置|接出|引出|新增|增加)|(?:从|由).*(?:接出|引出).*(?:支路|分支)", compact):
        try:
            branch_candidate = _local_parse_branch_intent(text)
            if branch_candidate is not None:
                return branch_candidate
            network_candidate = _local_parse_network_station_intent(text)
            if network_candidate is not None:
                return network_candidate
            return _local_parse_add_intent(text)
        except (
            ExplicitlyRejectedIntentError,
            InvalidIntentContractError,
            MissingConstraintsError,
            UnrecognizedIntentError,
        ):
            raise
        except (TypeError, ValueError) as exc:
            raise InvalidIntentContractError(str(exc)) from exc
    return {"action": "chat"}


_NETWORK_TARGET_PATTERN = r"(?:站房|厂站|母线|用户)(?:[A-Za-z]+|\d+)?|(?:备用|空置|空)"


def _normalize_network_target(value: str) -> str:
    target = re.sub(r"[\s（）()：:]+", "", value).strip("，,、；;。的")
    target = re.sub(r"^(?:一个|一台|一处|某个|其中一个)", "", target)
    if target.startswith("厂站"):
        target = "站房" + target.removeprefix("厂站")
    if target in {"用户", "用户端", "用户侧"}:
        return "用户"
    if target in {"备用", "空置", "空"}:
        return "备用"
    return target


def _network_targets(compact: str, station_name: str) -> list[str]:
    """Extract ordered external targets from a multi-terminal station request."""
    target_pattern = _NETWORK_TARGET_PATTERN
    candidates: list[tuple[int, str]] = []
    # Prefer explicit per-bay clauses: “开关1连接站房A”“某个间隔连用户”。
    explicit_pattern = (
        rf"(?:负荷开关|隔离开关|断路器|刀闸|开关|间隔)\d*"
        rf"(?:对接|连接|连到|接入|连|带)(?:一个|一台)?({target_pattern})"
    )
    for match in re.finditer(explicit_pattern, compact):
        candidates.append((match.start(), _normalize_network_target(match.group(1))))

    # Also support an ordered list: “分别连接站房A、站房B、一个用户和一个备用”。
    list_match = re.search(
        rf"分别(?:地)?(?:连接|接入|对接|分配为|设置为)?(.+?)(?:[。；;]|$)",
        compact,
    )
    if list_match:
        for match in re.finditer(target_pattern, list_match.group(1)):
            candidates.append((list_match.start(1) + match.start(), _normalize_network_target(match.group(0))))

    # Generic ordered clauses such as “一个连站房A，一个连站房B”。
    generic_pattern = rf"(?:一个|一台|某个|其中(?:一|1)个)?(?:开关|间隔)?(?:对接|连接|连到|接入|连|带)(?:一个|一台)?({target_pattern})"
    for match in re.finditer(generic_pattern, compact):
        candidates.append((match.start(), _normalize_network_target(match.group(1))))

    ordered: list[str] = []
    for _, target in sorted(candidates, key=lambda item: item[0]):
        if not target or target == station_name or target in {"站房", "厂站"}:
            continue
        if target not in ordered:
            ordered.append(target)
    return ordered


def _local_parse_network_station_intent(text: str) -> dict[str, object] | None:
    """Build a deterministic multi-terminal station candidate without an API.

    A two-sided station on the selected feeder remains ``insert_station``.  We
    only choose ``add_station_network`` when the wording explicitly names at
    least two independent external station/bus targets (or per-bay target
    clauses), so a sentence such as “两端连接外部” keeps its feeder semantics.
    """
    compact = re.sub(r"[ \t]+", "", text.strip())
    if not re.search(rf"{ADD_VERB_PATTERN}.*站房|站房.*(?:站内|配置|间隔)", compact):
        return None
    station_name = _extract_station_name(compact)
    targets = _network_targets(compact, station_name)
    existing_targets = [
        target for target in targets
        if target not in {"用户", "备用"} and re.match(r"(?:站房|母线)\S*", target)
    ]
    # A list of three stations, or explicit “开关…连接站房A” clauses, is a
    # genuine many-terminal network.  Do not reinterpret feeder endpoint
    # pairs such as 开关00259/开关00295 as free-standing targets.
    has_named_station_targets = len(dict.fromkeys(existing_targets)) >= 2
    has_per_bay_clause = bool(re.search(r"(?:开关|间隔)\d*(?:对接|连接|连到|接入).*(?:站房|母线)", compact))
    if not (has_named_station_targets or has_per_bay_clause):
        return None

    try:
        base = _local_parse_add_intent(text)
    except (MissingConstraintsError, UnrecognizedIntentError):
        # Remove the target-list tail before falling back to the station
        # quantity parser; target semantics are attached below.
        prefix = re.split(r"(?:分别(?:地)?(?:连接|接入|对接)|一个连|某个开关连|某个间隔连)", compact, maxsplit=1)[0]
        base = _local_parse_add_intent(prefix)
    bays = [dict(item) for item in base.get("bays", []) if isinstance(item, dict)]
    if not bays:
        return None
    if len(targets) > len(bays):
        raise ValueError(
            f"站房间隔数量为 {len(bays)}，但外部连接目标有 {len(targets)} 个；请补充间隔或删减目标"
        )
    references: list[str] = []
    for index, target in enumerate(targets):
        bay = bays[index]
        if target == "备用":
            bay["role"] = "spare"
            bay.pop("attachment", None)
        elif target == "用户":
            bay["role"] = "branch"
            bay["attachment"] = {"kind": "new_consumer", "object_name": ""}
        else:
            bay["role"] = "branch"
            bay["attachment"] = {"kind": "existing", "target": target}
            if target not in references:
                references.append(target)
    for index, bay in enumerate(bays):
        if index >= len(targets) and not bay.get("attachment"):
            bay["role"] = "spare"
    if not references:
        return None
    side = "bottom" if re.search(r"站房(?:在)?(?:下方|底部)|母线(?:位于|放在|在)?(?:下方|底部)", compact) else "auto"
    return {
        "action": "add_station_network",
        "station_name": station_name,
        "bays": bays,
        "busbar_position": "bottom" if re.search(r"母线(?:位于|放在|在)?(?:下方|底部)", compact) else "top",
        "placement": {"references": references, "side": side},
    }


def _branch_placement_count(text, devices, initial=None):
    """Resolve explicit placement over the whole instruction, without adding devices."""
    placements = {}
    def assign(index, inside):
        if index in placements and placements[index] != inside:
            raise MissingConstraintsError([f"{devices[index]['object_name']}同时被指定在站内和站外"])
        placements[index] = inside
    if initial is not None:
        for index in range(len(devices)):
            assign(index, index < initial)
    zone = r'站房内部|站房外部|站内|站外|房内|房外|出站后'
    number_map = {'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    for clause in re.split(r'[，,；;。\n]', text):
        zones = list(re.finditer(zone, clause))
        if not zones:
            continue
        for zi, location in enumerate(zones):
            inside = location.group() in {'站房内部','站内','房内'}
            begin = zones[zi-1].end() if zi else 0
            before = clause[begin:location.start()]
            after = clause[location.end():zones[zi+1].start() if zi+1<len(zones) else len(clause)]
            subject = before if re.search(EQUIPMENT_LABEL_PATTERN, before) or re.search(r'前|第|全部|均|都|台设备', before) else after
            ordinal = re.search(r'(前|第)([一二两三四五六七八九\d]+)(?:台|个)', subject)
            if ordinal:
                n = int(ordinal[2]) if ordinal[2].isdigit() else number_map.get(ordinal[2],0)
                if not 1 <= n <= len(devices):
                    raise MissingConstraintsError(['站内外布置引用的设备序号超出设备数量'])
                for index in (range(n) if ordinal[1]=='前' else [n-1]):assign(index,inside)
                continue
            matched = False
            for match in re.finditer(rf'({EQUIPMENT_LABEL_PATTERN})(\d*)',subject):
                kind,prefix = _device_kind_and_prefix(match[1])
                indexes=[i for i,d in enumerate(devices) if d['device_type']==kind and
                         (not match[2] or d['object_name']==normalize_name(prefix,match[2]))]
                for index in indexes:assign(index,inside);matched=True
            if not matched and re.search(r'全部|均|都|[三四五六七八九\d]+台设备',subject):
                for index in range(len(devices)):assign(index,inside)
    if not placements:
        return None
    # The existing layout supports one boundary: an internal prefix followed
    # by external devices. Do not silently turn a re-entry into all-internal.
    candidates=[n for n in range(len(devices)+1)
                if all((index<n)==inside for index,inside in placements.items())]
    if not candidates:
        raise MissingConstraintsError(['当前支路仅支持先站内后站外，不能出站后再次进入站房'])
    if len(candidates)!=1:
        raise MissingConstraintsError(['请明确其余设备在站内还是站外，以确定出站位置'])
    return candidates[0]


def _local_parse_branch_intent(text: str) -> dict[str, object] | None:
    """Parse a mother-bus branch locally when its ordered devices are clear."""
    compact = re.sub(r"[ \t]+", "", text.strip())
    if not re.search(r"(?:支路|分支)", compact) or not re.search(
        rf"{ADD_VERB_PATTERN}|(?:从|由).*(?:引出|接出)", compact
    ):
        return None
    origin_match = re.search(r"(?:从|由)(.+?)(?=(?:引出|接出))", compact)
    if not origin_match:
        origin_match = re.search(r"(.+?)(?=(?:新增|增加).*(?:支路|分支))", compact)
    if not origin_match:
        return None
    origin = re.sub(r"(母线|汇流排)上$", r"\1", origin_match.group(1).strip("，,、；;：:"))
    origin = re.sub(r'^(?:从|由)', '', origin)
    # Preserve the order in which the equipment is written.  The origin and
    # termination clauses contain no supported equipment labels, so scanning
    # the whole sentence is deterministic and does not require an LLM.
    devices: list[dict[str, str]] = []
    station_device_count = None
    device_pattern = rf"({EQUIPMENT_LABEL_PATTERN})(\d*)"
    device_text = re.split(r"(?:末端|终点|尾端|最后)", compact[origin_match.end():], maxsplit=1)[0]
    device_text = device_text.split('。', 1)[0]
    for match in re.finditer(device_pattern, device_text):
        label, number = match.group(1), match.group(2)
        kind, prefix = _device_kind_and_prefix(label)
        before = device_text[max(0, match.start() - 12):match.start()]
        after = device_text[match.end():match.end() + 12]
        outside = re.search(r'(?:站外|房外)[^，,；;。]*$', before) or re.match(
            r'(?:放在|位于|布置在|设在)(?:站外|房外)', after)
        if outside and station_device_count is None:
            station_device_count = len(devices)
        devices.append({
            "device_type": kind,
            "object_name": normalize_name(prefix, number) if number else "",
        })
    if not devices:
        return None
    if re.search(r'(?:均|全部|都)(?:放在|位于|布置在|设在)(?:站房内部|站内|房内)', compact):
        if station_device_count is not None and station_device_count < len(devices):
            raise MissingConstraintsError(['设备同时被指定为站内和站外，请明确布置要求'])
        station_device_count = len(devices)
    station_device_count = _branch_placement_count(compact, devices, station_device_count)
    termination: dict[str, str]
    terminal_clause = re.search(r'(?:末端|终点|尾端|最后)[^，,；;。\n]*', compact)
    existing_match = re.search(
        rf"(?:末端|终点|尾端|接到|连接)(?:一个|一台)?(({_NETWORK_TARGET_PATTERN})|(?:开关|刀闸|断路器|配变)\d+)",
        terminal_clause.group(0) if terminal_clause else compact,
    )
    new_user = re.search(r'(?:最后|末端|终点|尾端)[^，,；;。\n]*?(?:新增|新建|新)用户([A-Za-z0-9]*)', compact)
    if new_user:
        termination = {"kind": "new_consumer", "object_name": '用户' + new_user.group(1) if new_user.group(1) else ''}
    elif existing_match:
        target = _normalize_network_target(existing_match.group(1))
        if target == "用户":
            termination = {"kind": "new_consumer", "object_name": ""}
        elif target == "备用":
            termination = {"kind": "open_cable_head", "object_name": ""}
        else:
            termination = {"kind": "existing", "target": target}
    elif re.search(r"(?:末端|终点|尾端).{0,8}用户", compact):
        termination = {"kind": "new_consumer", "object_name": ""}
    else:
        termination = {"kind": "open_cable_head", "object_name": ""}
    direction = "auto"
    direction_match = re.search(r"(?:向|往|在)(上方?|下方?|左侧?|右侧?)", compact)
    if direction_match:
        direction = {"上": "top", "上方": "top", "下": "bottom", "下方": "bottom", "左": "left", "左侧": "left", "右": "right", "右侧": "right"}.get(direction_match.group(1), "auto")
    return {
        "action": "add_branch",
        "origin": origin,
        "devices": devices,
        "termination": termination,
        "direction": direction,
        **({'station_device_count': station_device_count} if station_device_count is not None else {}),
    }


def _device_kind_and_prefix(label: str) -> tuple[str, str]:
    if label in {"隔离开关", "刀闸"}:
        return "disconnector", "刀闸"
    if label == "断路器":
        return "breaker", "断路器"
    if label == "负荷开关":
        return "load_switch", "开关"
    if label in {"配变", "变压器"}:
        return "transformer", "配变"
    # In a station-bay description, an unqualified “开关” follows the
    # dataset convention and means a load-switch bay. Outside a station the
    # serial-device parser still maps plain “开关” to the generic switch kind.
    return "load_switch", "开关"


def _normalize_endpoint_hints(values: object) -> list[str]:
    """Preserve explicit references; document resolution owns identity checks."""
    if not isinstance(values, list):
        raise InvalidIntentContractError("endpoint_names 必须是列表")
    normalized: list[str] = []
    for raw in values:
        if not isinstance(raw, str) or not raw.strip():
            raise InvalidIntentContractError("端点引用必须是非空名称或图元 ID")
        name = raw.strip()
        match = re.fullmatch(rf"({EQUIPMENT_LABEL_PATTERN})(\d+)", name)
        if not match:
            # Resolved UIDs and ObjectIDs must survive repeated validation.
            # Unknown references are reported by the document resolver, never
            # silently removed from an otherwise executable command.
            if name not in normalized:
                normalized.append(name)
            continue
        kind, prefix = _device_kind_and_prefix(match.group(1))
        if kind not in {"switch", "load_switch", "breaker", "disconnector"}:
            raise InvalidIntentContractError(f"串入端点必须是开关类设备：{name}")
        candidate = normalize_name(prefix, match.group(2))
        if candidate not in normalized:
            normalized.append(candidate)
    return normalized


def _local_parse_add_intent(text: str) -> dict[str, object]:
    """Parse common power-equipment instructions without spending model tokens."""
    text = _normalize_command_language(text)
    compact = re.sub(r"[ \t]+", "", text)
    _reject_negated_edit(compact)
    station_requested = bool(
        re.search(rf"{ADD_VERB_PATTERN}.*站房|站房.*(?:站内|配置)", compact)
    )
    if station_requested:
        station_name = _extract_station_name(compact)
        numbered = re.search(r"编号分别为([^。；;\n]+)", compact)
        configured = re.search(r"站内(?:依次)?配置([^。；;\n]+)", compact)
        named_source = numbered.group(1) if numbered else configured.group(1) if configured else ""
        # A compact sentence often continues directly with topology clauses
        # (e.g. “配置3台负荷开关，开关03301对接开关00259”).  Only the
        # equipment-list part belongs to ``named_specs``; target-side numbers
        # must not be mistaken for additional station bays.
        named_source = re.split(
            r"(?:对接|连接|连到|接入|连|带)(?=(?:站房|厂站|母线|用户|开关|刀闸|断路器|配变))",
            named_source,
            maxsplit=1,
        )[0]
        named_specs = (
            re.findall(rf"({EQUIPMENT_LABEL_PATTERN})(\d+)", named_source)
            if named_source
            else []
        )
        quantity_specs = re.findall(
            rf"(\d+|[零一二两三四五六七八九十]+)(?:台|个)?({EQUIPMENT_LABEL_PATTERN})",
            compact,
        )
        planned_bays: list[dict[str, object]] = []
        for count_text, label in quantity_specs:
            count = _equipment_count(count_text)
            if count is None or count < 1:
                raise ValueError("站房各类设备数量必须是正整数")
            kind, _ = _device_kind_and_prefix(label)
            planned_bays.extend(
                {"device_type": kind, "object_name": "", "role": ""}
                for _ in range(count)
            )
        if not planned_bays:
            interval_match = re.search(
                rf"(\d+|[零一二两三四五六七八九十]+)(?:个)?"
                rf"({EQUIPMENT_LABEL_PATTERN})?间隔",
                compact,
            )
            interval_count = _equipment_count(interval_match.group(1)) if interval_match else None
            if interval_count:
                interval_kind = (
                    _device_kind_and_prefix(interval_match.group(2))[0]
                    if interval_match and interval_match.group(2)
                    else "load_switch"
                )
                planned_bays = [
                    {"device_type": interval_kind, "object_name": "", "role": ""}
                    for _ in range(interval_count)
                ]

        device_name_pattern = rf"({EQUIPMENT_LABEL_PATTERN}\d+)"
        link_pairs = re.findall(rf"{device_name_pattern}(?:对接|连接){device_name_pattern}", compact)
        spare_names = re.findall(rf"{device_name_pattern}(?:作|为)?备用", compact)
        branch_names = re.findall(rf"{device_name_pattern}(?:作|为)?(?:分支|馈线间隔)", compact)
        consumer_links = re.findall(
            rf"{device_name_pattern}(?:对接|连接|连到|接入|连|带)(?:一(?:个|台))?用户(\d*)",
            compact,
        )
        described_names = (
            [pair[0] for pair in link_pairs]
            + spare_names
            + branch_names
            + [pair[0] for pair in consumer_links]
        )
        known_specs = set(named_specs)
        named_specs.extend(
            spec
            for name in dict.fromkeys(described_names)
            if (match := re.fullmatch(rf"({EQUIPMENT_LABEL_PATTERN})(\d+)", name))
            for spec in [(match.group(1), match.group(2))]
            if spec not in known_specs
        )
        if not planned_bays and named_specs:
            for label, number in named_specs:
                kind, prefix = _device_kind_and_prefix(label)
                planned_bays.append(
                    {
                        "device_type": kind,
                        "object_name": normalize_name(prefix, number),
                        "role": "",
                    }
                )
        elif planned_bays and named_specs:
            occupied: set[int] = set()
            for label, number in named_specs:
                kind, prefix = _device_kind_and_prefix(label)
                target_index = next(
                    (
                        index
                        for index, bay in enumerate(planned_bays)
                        if index not in occupied and bay["device_type"] == kind
                    ),
                    None,
                )
                if target_index is None:
                    raise ValueError(
                        f"站房设备数量与编号列表矛盾：没有可分配给“{label}{number}”的对应间隔"
                    )
                planned_bays[target_index]["object_name"] = normalize_name(prefix, number)
                occupied.add(target_index)
        if not planned_bays:
            raise MissingConstraintsError(["站内间隔数量或完整的间隔设备列表"])
        roles = ["spare"] * len(planned_bays)
        named_indexes = {
            bay["object_name"]: index
            for index, bay in enumerate(planned_bays)
            if bay["object_name"]
        }
        linked_bays = [pair[0] for pair in link_pairs if pair[0] in named_indexes]
        if len(planned_bays) == 1:
            roles[0] = "through"
        elif len(linked_bays) >= 2:
            roles[named_indexes[linked_bays[0]]] = "entry"
            roles[named_indexes[linked_bays[1]]] = "exit"
            for name in linked_bays[2:]:
                roles[named_indexes[name]] = "branch"
        elif len(linked_bays) == 1:
            entry_index = named_indexes[linked_bays[0]]
            roles[entry_index] = "entry"
            roles[0 if entry_index == len(planned_bays) - 1 else len(planned_bays) - 1] = "exit"
        else:
            roles[0], roles[-1] = "entry", "exit"
        for name in spare_names:
            if name in named_indexes and roles[named_indexes[name]] not in {"entry", "exit"}:
                roles[named_indexes[name]] = "spare"
        for name in branch_names:
            if name in named_indexes and roles[named_indexes[name]] not in {"entry", "exit"}:
                roles[named_indexes[name]] = "branch"
        for device_name, consumer_number in consumer_links:
            index = named_indexes.get(device_name)
            if index is None:
                continue
            if roles[index] == "spare":
                roles[index] = "branch"
            planned_bays[index]["attachment"] = {
                "kind": "new_consumer",
                "object_name": normalize_name("用户", consumer_number) if consumer_number else "",
            }
        central_consumer_links = re.findall(
            r"中间(?:的)?(?:开关|间隔)?(?:对接|连接|连到|接入|连|带)"
            r"(?:一(?:个|台))?用户(\d*)",
            compact,
        )
        for consumer_number in central_consumer_links:
            candidates = [
                index
                for index, bay in enumerate(planned_bays)
                if "attachment" not in bay and roles[index] not in {"entry", "exit", "through"}
            ]
            if not candidates:
                raise MissingConstraintsError(["可用于连接用户的中间间隔"])
            center = (len(planned_bays) - 1) / 2
            index = min(candidates, key=lambda candidate: (abs(candidate - center), candidate))
            if roles[index] == "spare":
                roles[index] = "branch"
            planned_bays[index]["attachment"] = {
                "kind": "new_consumer",
                "object_name": normalize_name("用户", consumer_number) if consumer_number else "",
            }
        generic_consumer_links = re.findall(
            r"(?:(?:某个|一个|任一|其中(?:一|1)个))?(?:开关|间隔)"
            r"(?:对接|连接|连到|接入|连|带)(?:一(?:个|台))?用户(\d*)",
            compact,
        )
        for consumer_number in generic_consumer_links:
            candidates = [
                index
                for index, bay in enumerate(planned_bays)
                if "attachment" not in bay and roles[index] not in {"entry", "exit", "through"}
            ]
            if not candidates:
                candidates = [
                    index for index, bay in enumerate(planned_bays) if "attachment" not in bay
                ]
            if not candidates:
                raise MissingConstraintsError(["需要连接用户的具体站内间隔"])
            index = candidates[0]
            if roles[index] == "spare":
                roles[index] = "branch"
            planned_bays[index]["attachment"] = {
                "kind": "new_consumer",
                "object_name": normalize_name("用户", consumer_number) if consumer_number else "",
            }
        endpoints = [pair[1] for pair in link_pairs]
        busbar_position = "bottom" if re.search(r"母线(?:位于|放在|在)?(?:下方|底部)", compact) else "top"
        for bay, role in zip(planned_bays, roles):
            bay["role"] = role
        intent: dict[str, object] = {
            "action": "insert_station",
            "station_name": station_name,
            "bays": planned_bays,
            "endpoint_names": list(dict.fromkeys(endpoints)),
            "busbar_position": busbar_position,
        }
        return validate_add_intent(intent)

    chain_match = re.search(rf"{ADD_VERB_PATTERN}(.+?)(?:组合)?$", compact)
    if chain_match and re.search(r"[-—→、,，]", chain_match.group(1)):
        tokens = [token for token in re.split(r"[-—→、,，]", chain_match.group(1)) if token]
        devices: list[dict[str, str]] = []
        for token in tokens:
            token = token.removesuffix("组合")
            number_match = re.search(r"(\d+)", token)
            number = number_match.group(1) if number_match else ""
            if "隔离开关" in token or "刀闸" in token:
                kind, prefix = "disconnector", "刀闸"
            elif "断路器" in token:
                kind, prefix = "breaker", "断路器"
            elif "负荷开关" in token:
                kind, prefix = "load_switch", "开关"
            elif "配变" in token or "变压器" in token:
                kind, prefix = "transformer", "配变"
            elif "开关" in token:
                kind, prefix = "switch", "开关"
            else:
                raise ValueError(f"组合中存在无法识别的设备：{token}")
            devices.append({"device_type": kind, "object_name": normalize_name(prefix, number) if number else ""})
        if len(devices) >= 2:
            return validate_add_intent({"action": "insert_chain", "devices": devices})

    patterns = (
        (rf"{ADD_VERB_PATTERN}(?:一台)?负荷开关(?:(?:编号为)?[：:]?(\d+))?", "load_switch", "开关"),
        (rf"{ADD_VERB_PATTERN}(?:一台)?断路器(?:(?:编号为)?[：:]?(\d+))?", "breaker", "断路器"),
        (rf"{ADD_VERB_PATTERN}(?:一台)?刀闸(?:(?:编号为)?[：:]?(\d+))?", "disconnector", "刀闸"),
        (rf"{ADD_VERB_PATTERN}(?:一台)?(?:配变|变压器)(?:(?:编号为)?[：:]?(\d+))?", "transformer", "配变"),
        (rf"{ADD_VERB_PATTERN}(?:一台)?开关(?:(?:编号为)?[：:]?(\d+))?", "switch", "开关"),
    )
    for pattern, device_type, prefix in patterns:
        match = re.search(pattern, compact)
        if match:
            return {
                "action": "insert_serial",
                "device_type": device_type,
                "object_name": normalize_name(prefix, match.group(1)) if match.group(1) else "",
            }
    raise UnrecognizedIntentError(
        "未识别新增指令。示例：串入开关03301；新增站房003300，站内配置三台负荷开关……"
    )


def local_parse_add_intent(text: str) -> dict[str, object]:
    """Legacy three-action addition adapter backed by the unified parser."""
    command = local_parse_command(text)
    if command.get("action") not in {
        "insert_serial",
        "insert_chain",
        "insert_station",
    }:
        raise UnrecognizedIntentError(
            "该新增需求需要统一 command 入口处理；兼容新增入口仅支持线路串入设备、设备链或双端站房。"
        )
    return command


def _validate_add_intent(value: dict[str, object]) -> dict[str, object]:
    action = str(value.get("action", ""))
    if action == "needs_clarification":
        raw_missing = value.get("missing_constraints", [])
        missing = raw_missing if isinstance(raw_missing, list) else [str(raw_missing)]
        raise MissingConstraintsError([str(item) for item in missing])
    if action == "insert_serial":
        device_type = str(value.get("device_type", ""))
        if not device_type:
            raise MissingConstraintsError(["需要串入的设备类型"])
        if device_type not in DEVICE_TYPES:
            raise ValueError("AI 返回了不支持的设备类型")
        object_name = str(value.get("object_name", "")).strip()
        return {"action": action, "device_type": device_type, "object_name": object_name}
    if action == "insert_station":
        station_name = str(value.get("station_name", "")).strip()
        raw_bays = value.get("bays")
        if raw_bays is None:
            raw_switches = value.get("switch_names", [])
            if not isinstance(raw_switches, list):
                raise MissingConstraintsError(["站内间隔数量或完整的间隔设备列表"])
            raw_bays = [
                {"device_type": "load_switch", "object_name": str(item), "role": ""}
                for item in raw_switches
            ]
        if not isinstance(raw_bays, list) or not raw_bays:
            raise MissingConstraintsError(["站内间隔数量或完整的间隔设备列表"])
        stated_count = value.get("bay_count")
        if stated_count not in {None, ""}:
            try:
                bay_count = int(str(stated_count))
            except ValueError as exc:
                raise ValueError("站房间隔数量必须是正整数") from exc
            if bay_count != len(raw_bays):
                raise ValueError(
                    f"站房间隔数量为 {bay_count}，但间隔设备列表包含 {len(raw_bays)} 项；数量与编号列表矛盾"
                )
        bays: list[dict[str, object]] = []
        for index, raw in enumerate(raw_bays, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"站房第 {index} 个间隔必须是 JSON 对象")
            device_type = str(raw.get("device_type", "")).strip()
            if not device_type:
                raise MissingConstraintsError([f"站房第 {index} 个间隔的设备类型"])
            if device_type not in DEVICE_TYPES:
                raise ValueError(f"站房第 {index} 个间隔包含不支持的设备类型：{device_type}")
            bay: dict[str, object] = {
                "device_type": device_type,
                "object_name": str(raw.get("object_name", "")).strip(),
                "role": _station_role(raw.get("role", "")),
            }
            attachment = raw.get("attachment")
            if attachment is not None:
                if not isinstance(attachment, dict):
                    raise ValueError(f"站房第 {index} 个间隔的挂接目标必须是 JSON 对象")
                kind = str(attachment.get("kind", "")).strip()
                if kind != "new_consumer":
                    raise ValueError(f"站房第 {index} 个间隔包含不支持的挂接目标：{kind}")
                bay["attachment"] = {
                    "kind": kind,
                    "object_name": str(attachment.get("object_name", "")).strip(),
                }
            bays.append(bay)
        entry_indexes = [index for index, bay in enumerate(bays) if bay["role"] == "entry"]
        exit_indexes = [index for index, bay in enumerate(bays) if bay["role"] == "exit"]
        through_indexes = [index for index, bay in enumerate(bays) if bay["role"] == "through"]
        if len(bays) == 1:
            bays[0]["role"] = "through"
        elif len(entry_indexes) > 1 or len(exit_indexes) > 1 or through_indexes:
            raise ValueError("串入一条馈线的站房只能指定一个进线间隔和一个出线间隔")
        else:
            if entry_indexes:
                entry_index = entry_indexes[0]
            else:
                explicit_exit = exit_indexes[0] if exit_indexes else None
                entry_index = len(bays) - 1 if explicit_exit == 0 else 0
            if exit_indexes:
                exit_index = exit_indexes[0]
            else:
                exit_index = 0 if entry_index == len(bays) - 1 else len(bays) - 1
            if entry_index == exit_index:
                raise ValueError("多间隔站房的进线间隔和出线间隔不能是同一个")
            for index, bay in enumerate(bays):
                if index == entry_index:
                    bay["role"] = "entry"
                elif index == exit_index:
                    bay["role"] = "exit"
                elif not bay["role"]:
                    bay["role"] = "spare"
        for bay in bays:
            if isinstance(bay.get("attachment"), dict) and bay["role"] == "spare":
                bay["role"] = "branch"
        endpoints = _normalize_endpoint_hints(value.get("endpoint_names", []))
        if len(endpoints) > 2:
            raise MissingConstraintsError(["额外分支间隔所连接的目标线路及串入位置"])
        named_devices = [str(bay["object_name"]) for bay in bays if bay["object_name"]]
        if len(set(named_devices)) != len(named_devices):
            raise ValueError("已提供的站内设备编号必须互不相同")
        consumer_names = [
            str(bay["attachment"]["object_name"])
            for bay in bays
            if isinstance(bay.get("attachment"), dict)
            and bay["attachment"].get("object_name")
        ]
        if len(set(consumer_names)) != len(consumer_names):
            raise ValueError("已提供的用户编号必须互不相同")
        busbar_position = str(value.get("busbar_position", "top")).strip().lower()
        busbar_position = {"上": "top", "上方": "top", "顶部": "top", "下": "bottom", "下方": "bottom", "底部": "bottom"}.get(
            busbar_position, busbar_position
        )
        if busbar_position not in {"top", "bottom"}:
            raise ValueError("母线位置仅支持 top/上方 或 bottom/下方")
        return {
            "action": action,
            "station_name": station_name,
            "bays": bays,
            "endpoint_names": endpoints,
            "busbar_position": busbar_position,
            "derived_requirements": ["shared_busbar", "cable_head_per_bay"],
        }
    if action == "insert_chain":
        devices = _validated_devices(value.get("devices", []), minimum=2, unique_names=False)
        return {"action": action, "devices": devices}
    raise ValueError("AI 返回了不支持的 action")


def validate_add_intent(value: dict[str, object]) -> dict[str, object]:
    """Validate an addition and classify contract defects separately."""
    try:
        return _validate_add_intent(value)
    except (MissingConstraintsError, InvalidIntentContractError):
        raise
    except (TypeError, ValueError) as exc:
        raise InvalidIntentContractError(str(exc)) from exc


def _validated_devices(
    raw_devices: object,
    minimum: int = 1,
    *,
    unique_names: bool = True,
) -> list[dict[str, str]]:
    if not isinstance(raw_devices, list) or len(raw_devices) < minimum:
        qualifier = "至少两个设备" if minimum > 1 else "至少一个设备"
        raise MissingConstraintsError([f"设备链中的设备类型及先后顺序（{qualifier}）"])
    devices: list[dict[str, str]] = []
    for index, raw in enumerate(raw_devices, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"设备链第 {index} 项必须是 JSON 对象")
        device_type = str(raw.get("device_type", "")).strip()
        if not device_type:
            raise MissingConstraintsError([f"设备链第 {index} 个设备的类型"])
        if device_type not in DEVICE_TYPES:
            raise ValueError(f"设备链第 {index} 个设备类型不受支持：{device_type}")
        devices.append(
            {
                "device_type": device_type,
                "object_name": str(raw.get("object_name", "")).strip(),
            }
        )
    names = [item["object_name"] for item in devices if item["object_name"]]
    if unique_names and len(names) != len(set(names)):
        raise ValueError("设备链中已提供的设备编号必须互不相同")
    return devices


def _model_delete_targets(value: dict[str, object]) -> list[str]:
    """Accept common model field names while keeping deletion semantics local."""
    raw_items: list[object] = []
    targets = value.get("targets")
    if isinstance(targets, list):
        raw_items.extend(targets)
    elif targets is not None and targets != "":
        raw_items.append(targets)
    for key in (
        "target",
        "target_name",
        "station_name",
        "station_id",
        "device_name",
        "object_name",
        "name",
        "object_id",
        "uid",
    ):
        item = value.get(key)
        if item is not None and item != "":
            raw_items.append(item)
    extracted: list[str] = []
    for item in raw_items:
        if isinstance(item, dict):
            candidate = next(
                (
                    str(item.get(key, "")).strip()
                    for key in (
                        "target", "target_name", "object_name", "station_name",
                        "station_id", "device_name", "name", "object_id", "uid",
                    )
                    if str(item.get(key, "")).strip()
                ),
                "",
            )
        else:
            candidate = str(item).strip()
        if candidate:
            extracted.append(_normalize_delete_target(candidate))
    return list(dict.fromkeys(extracted))


def _validate_command(value: dict[str, object]) -> dict[str, object]:
    """Validate the model's high-level edit plan; never accept SVG/XML output."""
    action = str(value.get("action", "")).strip().lower()
    delete_aliases = {
        "delete",
        "delete_station",
        "delete_device",
        "delete_element",
        "remove",
        "remove_station",
        "remove_device",
        "remove_element",
        "删除",
        "删除站房",
        "删除设备",
    }
    if (
        action in delete_aliases
        or action.startswith(("delete", "remove"))
        or action.endswith(("_delete", "_remove"))
    ):
        action = "delete"
    if action == "needs_clarification":
        raw_missing = value.get("missing_constraints", [])
        missing = raw_missing if isinstance(raw_missing, list) else [str(raw_missing)]
        raise MissingConstraintsError([str(item) for item in missing])
    if action == "chat":
        return {"action": "chat", "message": str(value.get("message", "")).strip()}
    if action == "delete":
        targets = _model_delete_targets(value)
        if not targets:
            raise MissingConstraintsError(["需要删除的图元名称、ObjectID 或 SVG ID"])
        result = {"action": "delete", "targets": targets}
        reconnect = str(value.get("reconnect", "default"))
        if reconnect not in {"default", "required"}:
            raise MissingConstraintsError(["支持的删除连接策略：default 或 required"])
        if reconnect == "required":
            if len(targets) != 1:
                raise MissingConstraintsError(["必须直连的删除操作暂需指定一个根设备或站房"])
            result["reconnect"] = reconnect
        if value.get("source_name"):
            result["source_name"] = str(value["source_name"]).strip()
        return result
    if action in {"insert_serial", "insert_chain", "insert_station"}:
        intent = validate_add_intent(value)
        intent["line_target"] = str(value.get("line_target", "")).strip()
        position = value.get("position", "middle")
        intent["position"] = position if isinstance(position, (int, float)) else str(position).strip() or "middle"
        return intent
    if action == "add_station_network":
        raw_bays = value.get("bays", [])
        if not isinstance(raw_bays, list) or not raw_bays:
            raise MissingConstraintsError(["站内间隔数量和每个间隔的设备类型"])
        bays: list[dict[str, object]] = []
        names: list[str] = []
        existing_targets: list[str] = []
        for index, raw in enumerate(raw_bays, 1):
            if not isinstance(raw, dict):
                raise ValueError(f"站房第 {index} 个间隔必须是 JSON 对象")
            device_type = str(raw.get("device_type", "")).strip()
            if device_type not in DEVICE_TYPES:
                raise ValueError(f"站房第 {index} 个间隔设备类型不受支持：{device_type or '空'}")
            name = str(raw.get("object_name", "")).strip()
            if name:
                names.append(name)
            role = str(raw.get("role", "")).strip().lower()
            if role not in {"", "spare", "branch", "external"}:
                raise ValueError(f"站房第 {index} 个间隔角色无效：{role}")
            bay: dict[str, object] = {
                "device_type": device_type,
                "object_name": name,
                "role": role,
            }
            attachment = raw.get("attachment")
            if attachment is not None:
                if not isinstance(attachment, dict):
                    raise ValueError(f"站房第 {index} 个间隔的连接目标必须是 JSON 对象")
                kind = str(attachment.get("kind", "")).strip()
                if kind == "existing":
                    target = str(attachment.get("target", "")).strip()
                    if not target:
                        raise MissingConstraintsError([f"站房第 {index} 个间隔连接的既有目标"])
                    bay["attachment"] = {"kind": kind, "target": target}
                    bay["role"] = "branch"
                    existing_targets.append(target)
                elif kind == "new_consumer":
                    bay["attachment"] = {
                        "kind": kind,
                        "object_name": str(attachment.get("object_name", "")).strip(),
                    }
                    bay["role"] = "branch"
                elif kind in {"open_cable_head", "spare"}:
                    bay["role"] = "spare"
                else:
                    raise ValueError(f"站房第 {index} 个间隔连接目标类型不受支持：{kind}")
            elif not role:
                bay["role"] = "spare"
            bays.append(bay)
        if len(names) != len(set(names)):
            raise ValueError("站内已提供的设备编号必须互不相同")
        raw_placement = value.get("placement", {})
        if raw_placement is None:
            raw_placement = {}
        if not isinstance(raw_placement, dict):
            raise ValueError("站房位置 placement 必须是 JSON 对象")
        raw_references = raw_placement.get("references", [])
        references = (
            [str(item).strip() for item in raw_references if str(item).strip()]
            if isinstance(raw_references, list)
            else [str(raw_references).strip()] if str(raw_references).strip() else []
        )
        references = list(dict.fromkeys(references))
        side = str(raw_placement.get("side", "auto")).strip().lower()
        side = {"上": "top", "下": "bottom", "左": "left", "右": "right", "自动": "auto"}.get(side, side)
        if side not in {"auto", "top", "bottom", "left", "right"}:
            raise ValueError("站房相对位置仅支持 auto/top/bottom/left/right")
        canvas_region = str(raw_placement.get("canvas_region", "")).strip().lower()
        if not references and not existing_targets and not canvas_region:
            raise MissingConstraintsError(["新增站房相对哪个既有图元、或位于画布哪个区域"])
        return {
            "action": action,
            "station_name": str(value.get("station_name", "")).strip(),
            "bays": bays,
            "busbar_position": str(value.get("busbar_position", "top")).strip().lower() or "top",
            "placement": {
                "references": references,
                "side": side,
                "canvas_region": canvas_region,
            },
            "derived_requirements": ["shared_busbar", "cable_head_per_bay"],
        }
    if action == "add_branch":
        origin = str(value.get("origin", "")).strip()
        if not origin:
            raise MissingConstraintsError(["分支起点母线或站房"])
        devices = _validated_devices(value.get("devices"), minimum=1)
        raw_termination = value.get("termination", {"kind": "open_cable_head"})
        if not isinstance(raw_termination, dict):
            raise ValueError("分支末端 termination 必须是 JSON 对象")
        kind = str(raw_termination.get("kind", "open_cable_head")).strip()
        if kind == "existing":
            target = str(raw_termination.get("target", "")).strip()
            if not target:
                raise MissingConstraintsError(["分支末端连接的既有目标"])
            termination = {"kind": kind, "target": target}
        elif kind == "new_consumer":
            termination = {
                "kind": kind,
                "object_name": str(raw_termination.get("object_name", "")).strip(),
            }
        elif kind == "open_cable_head":
            termination = {
                "kind": kind,
                "object_name": str(raw_termination.get("object_name", "")).strip(),
            }
        else:
            raise ValueError(f"分支末端类型不受支持：{kind}")
        direction = str(value.get("direction", "auto")).strip().lower()
        direction = {"上": "top", "下": "bottom", "左": "left", "右": "right", "自动": "auto"}.get(direction, direction)
        if direction not in {"auto", "top", "bottom", "left", "right"}:
            raise ValueError("分支方向仅支持 auto/top/bottom/left/right")
        count = value.get('station_device_count')
        if count is not None and (type(count) is not int or not 0 <= count <= len(devices)):
            raise ValueError('station_device_count 必须是 0 到设备数量之间的整数')
        return {
            "action": action,
            "origin": origin,
            "devices": devices,
            "termination": termination,
            "direction": direction,
            **({'station_device_count': count} if count is not None else {}),
        }
    raise ValueError("AI 返回了不支持的 action")


def validate_command(value: dict[str, object]) -> dict[str, object]:
    """Validate the unified command and classify contract defects separately."""
    try:
        return _validate_command(value)
    except (MissingConstraintsError, InvalidIntentContractError):
        raise
    except (TypeError, ValueError) as exc:
        raise InvalidIntentContractError(str(exc)) from exc


def _parse_json_object(
    content: str,
    missing_message: str,
    object_message: str,
) -> dict[str, object]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise InvalidIntentContractError(missing_message) from exc
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as nested_exc:
            raise InvalidIntentContractError(missing_message) from nested_exc
    if not isinstance(value, dict):
        raise InvalidIntentContractError(object_message)
    return value


def parse_command_response(content: str) -> dict[str, object]:
    value = _parse_json_object(
        content,
        "AI 响应中没有 JSON 操作意图",
        "AI 操作意图必须是 JSON 对象",
    )
    return validate_command(value)


def parse_intent_response(content: str) -> dict[str, object]:
    value = _parse_json_object(
        content,
        "AI 响应中没有 JSON 新增意图",
        "AI 新增意图必须是 JSON 对象",
    )
    return validate_add_intent(value)


def _review_issues(value: dict[str, object]) -> list[str]:
    raw_issues = value.get("issues", [])
    issues = (
        [str(item).strip() for item in raw_issues]
        if isinstance(raw_issues, list)
        else [str(raw_issues).strip()]
    )
    return [item for item in issues if item]


def _parse_review(
    content: str,
    local_candidate: dict[str, object],
    validator: Callable[[dict[str, object]], dict[str, object]],
    *,
    accept_direct_action: bool = False,
) -> tuple[dict[str, object], str, list[str]]:
    value = _parse_json_object(
        content,
        "模型审核响应中没有 JSON 对象",
        "模型审核响应必须是 JSON 对象",
    )
    decision = str(value.get("review", "")).strip().lower()
    issues = _review_issues(value)
    def checked(candidate):
        result = validator(candidate)
        count = local_candidate.get('station_device_count')
        if local_candidate.get('action') == 'add_branch' and count is not None:
            if result.get('action') != 'add_branch' or result.get('devices') != local_candidate.get('devices'):
                raise MissingConstraintsError(['模型修改了设备清单，无法保留原指令的站内外布置要求'])
            if result.get('station_device_count', count) != count:
                raise MissingConstraintsError(['模型返回的站内外布置与原指令冲突'])
            result['station_device_count'] = count
        return result
    if accept_direct_action and not decision and value.get("action"):
        return checked(value), "revise", ["模型直接返回了归一化操作意图"]
    if decision == "accept":
        return validator(local_candidate), decision, issues
    if decision == "revise":
        revised = value.get("intent")
        if not isinstance(revised, dict):
            raise InvalidIntentContractError("模型判定 revise 时必须返回修正后的 intent")
        if (local_candidate.get("action") == revised.get("action") == "insert_station"
                and local_candidate.get("endpoint_names")
                and not revised.get("endpoint_names")):
            revised = {**revised, "endpoint_names": local_candidate["endpoint_names"]}
        return checked(revised), decision, issues
    if decision == "clarify":
        raw_missing = value.get("missing_constraints", issues)
        missing = raw_missing if isinstance(raw_missing, list) else [str(raw_missing)]
        raise MissingConstraintsError([str(item) for item in missing])
    raise InvalidIntentContractError("模型审核必须返回 accept、revise 或 clarify")


def parse_review_response(
    content: str, local_candidate: dict[str, object]
) -> tuple[dict[str, object], str, list[str]]:
    """Parse a model audit without letting an invalid audit mutate the SVG."""
    return _parse_review(content, local_candidate, validate_add_intent)


def parse_command_review_response(
    content: str, local_candidate: dict[str, object]
) -> tuple[dict[str, object], str, list[str]]:
    return _parse_review(
        content,
        local_candidate,
        validate_command,
        accept_direct_action=True,
    )
