"""UI-neutral entity retrieval over SVG facts, without geometry or LLM guesses."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re
import unicodedata


TYPE_WORDS = {
    "busbar": ("母线", "汇流排"),
    "disconnector": ("隔离开关", "刀闸"),
    "breaker": ("断路器",),
    "load_switch": ("负荷开关",),
    "transformer": ("配变", "变压器"),
    "consumer": ("用户", "负荷点"),
    "switch": ("开关",),
    "line": ("馈线", "线路", "电缆"),
    "station": ("环网箱", "环网柜", "站房", "厂站", "配电房"),
}
LAYER_TYPES = {
    "busbarsection_layer": "busbar", "disconnector_layer": "disconnector",
    "breaker_layer": "breaker", "compositeswitch_layer": "load_switch",
    "powertransformer_layer": "transformer", "energyconsumer_layer": "consumer",
    "aclinesegment_layer": "line", "substation_layer": "station",
}
REFERENCE_KEYS = {"target", "targets", "references", "origin", "line_target", "endpoint_names"}


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value))).casefold().strip("，,。;；:：")


def _terms(value: str) -> set[str]:
    """Whole identifiers only: 001 does not match 0010; keep leading zeroes."""
    return set(re.findall(r"[a-z][a-z0-9_-]*\d[a-z0-9_-]*|\d+|[a-z]+", normalize(value)))


def _kind(text: str) -> str:
    # A component type is more specific than the containing station.
    for kind, words in TYPE_WORDS.items():
        if any(word in text for word in words):
            return kind
    return ""


def _name_words(text: str) -> set[str]:
    text = re.sub(r"^(?:从|由)", "", text)
    text = re.sub(r"中的|内的|里的|里面的|那个|这个|当前选中|当前|选中|所属|里面|内部|编号|名称|名为|属于|进线|出线|的|该图元|图元", " ", text)
    for words in TYPE_WORDS.values():
        for word in words:
            text = text.replace(word, " ")
    text = re.sub(r"(?<![\u4e00-\u9fff])[上内里中](?![\u4e00-\u9fff])", " ", text)
    return set(re.findall(r"[\u4e00-\u9fff]+", text)) - {"从", "由", "在", "上", "内", "里", "中", "该"}


def contextual_reference(query: str, text: str) -> str:
    """Preserve the noun phrase around a short reference, not the whole action."""
    if not query or query not in text:
        return query
    for clause in re.split(r"[，,。；;\n]", text):
        if query not in clause:
            continue
        clause = re.split(r"拉一路|拉出|引出|接出|新增|增加|配置|先过|串入|插入", clause)[0]
        if query in clause and _kind(clause):
            if _kind(query) and _kind(query) == _kind(clause):
                return query
            return re.sub(r"^(?:请|帮我|从|由|连接到|连接|接到|删除|移除)+", "", clause).strip()
    return query


def command_references(command: dict) -> list[str]:
    found = []
    def visit(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, k)
        elif isinstance(value, list):
            for v in value:
                visit(v, key)
        elif key in REFERENCE_KEYS and isinstance(value, str) and value:
            found.append(value)
    visit(command)
    return list(dict.fromkeys(found))


def map_command_references(command: dict, resolve) -> dict:
    """Resolve existing references only; never rewrite names of new objects."""
    def visit(value, key=""):
        if isinstance(value, dict):
            return {k: visit(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, key) for v in value]
        if key in REFERENCE_KEYS and isinstance(value, str) and value:
            return resolve(value)
        return deepcopy(value)
    return visit(command)


class EntityResolver:
    """Exact identities, typed name clues and explicit parent membership.

    Semantic retrieval can establish uniqueness from whole identifier tokens
    plus type/owner constraints. Partial name matches are suggestions only.
    No candidate ranking is allowed to silently break a tie.
    """
    def __init__(self, records):
        self.records = {str(r["uid"]): r for r in records if str(r.get("layer", "")).casefold() != "text_layer" and r.get("kind") != "label"}
        self.aliases = defaultdict(set)
        self.uids = defaultdict(set)
        self.business_ids = defaultdict(set)
        self.identifiers = defaultdict(set)
        self.words = defaultdict(set)
        self.types = {}
        self.owners = defaultdict(set)
        self.roles = {}
        self.connections = defaultdict(set)
        for uid, record in self.records.items():
            self.owners[uid].update(str(x) for x in record.get("owner_uids", []))
            for member in record.get("members", []):
                self.owners[str(member)].add(uid)
        for uid, record in self.records.items():
            metadata = record.get("metadata") or {}
            self.uids[normalize(uid)].add(uid)
            if metadata.get("ObjectID"):
                self.business_ids[normalize(metadata["ObjectID"])].add(uid)
            name = str(metadata.get("ObjectName") or record.get("display_name") or uid)
            aliases = {uid, name, str(metadata.get("ObjectID") or ""), *record.get("aliases", []), *record.get("labels", [])} - {""}
            for alias in aliases:
                self.aliases[normalize(alias)].add(uid)
                for token in _terms(alias):
                    self.identifiers[token].add(uid)
                for word in _name_words(alias):
                    self.words[word].add(uid)
            kind = LAYER_TYPES.get(str(record.get("layer", "")).casefold())
            self.types[uid] = kind or (record.get("kind") if record.get("kind") in TYPE_WORDS else _kind(name)) or "object"
            props = record.get("properties") or {}
            role = str(props.get("role") or metadata.get("role") or "")
            self.roles[uid] = ("outgoing" if "出线" in name or role in {"exit", "outgoing"} else "incoming" if "进线" in name or role in {"entry", "incoming"} else "")
        for uid, record in self.records.items():
            metadata, props = record.get("metadata") or {}, record.get("properties") or {}
            for value in (metadata.get("DSUBSTATION_ID"), props.get("station_id"), props.get("owner_id")):
                matches = self.aliases.get(normalize(value), set()) if value else set()
                if len(matches) == 1:
                    self.owners[uid].update(matches - {uid})
            for ref in record.get("refs", []):
                targets = self.aliases.get(normalize(ref), set())
                if len(targets) == 1:
                    target = next(iter(targets))
                    self.connections[uid].add(target)
                    self.connections[target].add(uid)
        # Expand ancestor aliases to descendants using explicit membership only.
        for uid in self.records:
            queue = list(self.owners[uid])
            while queue:
                owner = queue.pop()
                for ancestor in self.owners[owner] - self.owners[uid] - {uid}:
                    self.owners[uid].add(ancestor)
                    queue.append(ancestor)

    def _expand_owners(self, uids):
        return set(uids) | {uid for uid in self.records if self.owners[uid] & set(uids)}

    def resolve(self, query: str | dict, *, selected_uid: str | None = None) -> dict:
        connected_to = None
        if isinstance(query, dict):
            text = str(query.get("text") or query.get("identifier") or "")
            text = " ".join([text, str(query.get("owner") or "")])
            explicit_kind = str(query.get("kind") or "")
            explicit_role = str(query.get("role") or "")
            connected_to = query.get("connected_to")
        else:
            text, explicit_kind, explicit_role = str(query), "", ""
        connection_phrase = re.fullmatch(r"(?:与|和)(.+?)相连的(.+)", text)
        if connection_phrase:
            connected_to, text = connection_phrase.groups()
        normalized = normalize(text)
        exact = self.uids.get(normalized) or self.business_ids.get(normalized) or self.aliases.get(normalized, set())
        kind = explicit_kind or _kind(normalized)
        role = explicit_role or ("outgoing" if "出线" in text else "incoming" if "进线" in text else "")
        # An exact full name/ID is already an identity; structured constraints
        # still apply, but words inside the full object name are not a new query.
        if exact and not explicit_kind and not explicit_role and not connected_to:
            return self._result(text, exact, "exact_identity")
        identifiers = _terms(text)
        words = _name_words(normalized)
        pool = set(self.records)
        anchored = False
        unknown = False
        evidence = []
        if connected_to:
            target = self.resolve(connected_to, selected_uid=selected_uid)
            if target["status"] != "unique":
                return self._result(text, set(), "connection_anchor_unresolved", unresolved=True)
            pool &= self.connections[target["matches"][0]["uid"]]
            anchored = True
            evidence.append("declared_connection")
        if re.search(r"这个|该图元|当前|选中", text) and not identifiers and not words:
            if selected_uid in self.records:
                pool &= self._expand_owners({selected_uid}) if kind else {selected_uid}
                anchored = True
                evidence.append("selection")
            else:
                return self._result(text, set(), "selection_unavailable", unresolved=True)
        if exact:
            pool &= self._expand_owners(exact) if kind else exact
            anchored = True
        for token in identifiers:
            matches = self._expand_owners(self.identifiers.get(token, set()))
            if not matches:
                unknown = True
            pool &= matches
            anchored = True
            evidence.append("identifier_token")
        for word in words:
            matches = self._expand_owners(self.words.get(word, set()))
            if not matches:
                unknown = True
            pool &= matches
            anchored = True
            evidence.append("name_or_owner")
        before_type = set(pool)
        if kind:
            allowed = {kind} if kind != "switch" else {"switch", "disconnector", "breaker", "load_switch"}
            pool = {uid for uid in pool if self.types[uid] in allowed}
            evidence.append("object_type")
        if role:
            pool = {uid for uid in pool if self.roles[uid] == role}
            evidence.append("explicit_role")
        if pool and (anchored or kind) and not unknown:
            return self._result(text, pool, "+".join(evidence) or "type")
        # No exact conclusion: offer nearby name matches but never call absent.
        suggestions = before_type if anchored else set()
        if not suggestions:
            for alias, uids in self.aliases.items():
                if normalized and len(normalized) >= 2 and normalized in alias:
                    suggestions.update(uids)
        return self._result(text, suggestions, "constraints_unresolved", unresolved=True)

    def _result(self, query, uids, evidence, *, unresolved=False):
        candidates = []
        for uid in sorted(uids):
            if uid not in self.records:
                continue
            r = self.records[uid]
            m = r.get("metadata") or {}
            candidates.append({"uid": uid, "name": m.get("ObjectName") or r.get("display_name") or uid,
                               "kind": self.types[uid], "evidence": evidence})
        return {"query": query, "status": "unresolved" if unresolved else "unique" if len(candidates) == 1 else "ambiguous",
                "count": len(candidates), "matches": candidates[:20], "reason": evidence}


__all__ = ["EntityResolver", "contextual_reference", "command_references", "map_command_references"]
