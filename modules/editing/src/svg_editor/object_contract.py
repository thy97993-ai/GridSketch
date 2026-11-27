"""Read-only, namespace-independent SVG object descriptions.

The parser recognizes both the original IEC-style layer SVGs used by SVG editor and
the generated 5.3 diagrams.  It deliberately reads only visible XML metadata;
it does not infer physical connectivity from drawn geometry.
"""

from __future__ import annotations

import base64
from collections import defaultdict
import gzip
from io import BytesIO
import json
from typing import Any


_LAYER_LABELS = {
    "definitions": "符号定义",
    "diagram-metadata": "图纸元数据",
    "gridsketch-topology-contract": "拓扑语义元数据",
    "room-containers": "站房容器",
    "legend": "图例",
    "edges": "连接",
    "station-bus-rails": "站内母线",
    "station-boundary-previews": "站房边界预览",
    "nodes": "图元",
    "labels": "标注",
    "diagnostics": "诊断标注",
    "trace-open-switch-markers": "备供断开点标注",
}

_LEGACY_LAYER_KINDS = {
    "aclinesegment_layer": "line",
    "busbarsection_layer": "busbar",
    "connline_layer": "connection",
    "junction_layer": "connection",
    "substation_layer": "station",
    "breaker_layer": "equipment",
    "compositeswitch_layer": "equipment",
    "disconnector_layer": "equipment",
    "fuse_layer": "equipment",
    "powertransformer_layer": "equipment",
    "energyconsumer_layer": "equipment",
    "text_layer": "label",
}

_GENERATED_KIND_MAP = {
    "equipment": "equipment",
    "line_end": "equipment",
    "tie_switch": "equipment",
    "tie_side_port": "connection",
    "station_port": "connection",
    "station": "station",
    "feeder": "feeder",
    "tie_feeder_port": "feeder",
    "connectivity_node": "connection",
    "busbar": "busbar",
    "busbar_section": "busbar",
    "display_ac_line_segment": "line",
}

_MAX_CONTRACT_BYTES = 64 * 1024 * 1024


def _local_name(tag: Any) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _classes(element: Any) -> set[str]:
    return set(str(element.get("class", "")).split())


def _dom_id(prefix: str, stable_value: str) -> str:
    token = "-".join(f"{ord(character):x}" for character in stable_value)
    return f"{prefix}-{token}"


def _data_properties(element: Any) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for key, value in element.attrib.items():
        local = _local_name(key)
        if local.startswith("data-"):
            properties[local[5:].replace("-", "_")] = str(value)
    classes = str(element.get("class", "")).strip()
    if classes:
        properties["class"] = classes
    title = next(
        (
            "".join(node.itertext()).strip()
            for node in element
            if _local_name(node.tag) == "title" and "".join(node.itertext()).strip()
        ),
        "",
    )
    if title:
        properties["title"] = title
    return properties


def _legacy_metadata(element: Any) -> tuple[dict[str, str], list[str], str]:
    values: dict[str, str] = {}
    refs: list[str] = []
    layer_name = ""
    metadata = next(
        (node for node in element if _local_name(node.tag) == "metadata"), None
    )
    if metadata is None:
        return values, refs, layer_name
    for node in metadata.iter():
        name = _local_name(node.tag)
        if name == "PSR_Ref":
            values.update({_local_name(key): str(value) for key, value in node.attrib.items()})
        elif name == "Layer_Ref":
            layer_name = str(node.get("ObjectName", ""))
        elif name == "GLink_Ref" and node.get("ObjectID"):
            refs.append(str(node.get("ObjectID")))
    return values, refs, layer_name


def _legacy_kind(layer: str, metadata: dict[str, str]) -> str:
    normalized = layer.casefold()
    if metadata.get("PSRType", "").casefold() == "zf01":
        return "station"
    if normalized in _LEGACY_LAYER_KINDS:
        return _LEGACY_LAYER_KINDS[normalized]
    if normalized.endswith("_layer"):
        return "equipment"
    return "object"


def _generated_kind(raw_kind: str, element: Any) -> str:
    normalized = raw_kind.strip().casefold()
    if normalized in _GENERATED_KIND_MAP:
        return _GENERATED_KIND_MAP[normalized]
    if "edge" in _classes(element) or element.get("data-edge-id"):
        return "connection"
    return normalized or "object"


def _generated_reason(kind: str, instance_id: str, aggregate: bool) -> str:
    if aggregate:
        return "生成图中的聚合/投影视图仅供查看，不能据此改写物理拓扑"
    if instance_id.startswith("derived:"):
        return "生成图中的派生实例仅供查看，不能据此改写物理拓扑"
    return (
        f"生成图的 {kind} 对象未携带编辑事务所需的双向 GLink 拓扑，"
        "当前仅支持查看"
    )


def _layer_label(element: Any) -> str:
    identifier = str(element.get("id", ""))
    if identifier in _LAYER_LABELS:
        return _LAYER_LABELS[identifier]
    if identifier.casefold() in _LEGACY_LAYER_KINDS:
        return {
            "line": "线路",
            "busbar": "母线",
            "connection": "连接",
            "station": "站房",
            "equipment": "设备",
            "label": "标注",
        }.get(_LEGACY_LAYER_KINDS[identifier.casefold()], identifier)
    return identifier or _local_name(element.tag)


def _semantic_contract_members(root: Any) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Read explicit contract membership with a bounded standard decoder."""
    metadata = next(
        (
            element
            for element in root.iter()
            if _local_name(element.tag) == "metadata"
            and element.get("id") == "gridsketch-topology-contract"
        ),
        None,
    )
    if metadata is None or not (metadata.text or "").strip():
        return {}, {}
    text = (metadata.text or "").strip()
    try:
        if metadata.get("data-encoding") == "gzip+base64":
            compressed = base64.b64decode(text, validate=True)
            with gzip.GzipFile(fileobj=BytesIO(compressed)) as stream:
                raw = stream.read(_MAX_CONTRACT_BYTES + 1)
            if len(raw) > _MAX_CONTRACT_BYTES:
                return {}, {}
            payload = json.loads(raw.decode("utf-8"))
        else:
            if len(text.encode("utf-8")) > _MAX_CONTRACT_BYTES:
                return {}, {}
            payload = json.loads(text)
    except (ValueError, OSError, UnicodeError, json.JSONDecodeError):
        return {}, {}
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        return {}, {}

    by_station: defaultdict[str, set[str]] = defaultdict(set)
    by_node: defaultdict[str, set[str]] = defaultdict(set)
    for item in payload["nodes"]:
        if not isinstance(item, dict):
            continue
        node_id = str(item.get("node_id") or "").strip()
        if not node_id:
            continue
        attributes = item.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        for station_id in (
            item.get("station_id"),
            attributes.get("room_id"),
            attributes.get("administrative_station_id"),
        ):
            if station_id:
                by_station[str(station_id)].add(node_id)
        for source in (item, attributes):
            for key in ("members", "member_node_ids", "semantic_members"):
                values = source.get(key)
                if isinstance(values, (list, tuple)):
                    by_node[node_id].update(str(value) for value in values if value)
    return (
        {key: sorted(values) for key, values in by_station.items()},
        {key: sorted(values) for key, values in by_node.items()},
    )


def describe_objects(root: Any) -> dict[str, Any]:
    """Return stable object, ownership and layer maps without mutating ``root``.

    ``root`` may be an ``xml.etree`` or lxml element.  Object keys are DOM ids
    when present.  Generated room containers, whose renderer intentionally has
    no DOM id, use the renderer-compatible synthetic ``room-<codepoints>`` key
    and expose ``properties.dom_id`` as ``None``.
    """

    objects: dict[str, dict[str, Any]] = {}
    owners: dict[str, str] = {}
    layers: dict[str, str] = {}
    element_by_id = {
        str(element.get("id")): element
        for element in root.iter()
        if element.get("id")
    }

    for child in list(root):
        identifier = str(child.get("id", ""))
        if identifier and _local_name(child.tag) in {"g", "defs", "metadata"}:
            layers[identifier] = _layer_label(child)

    generated = bool(root.get("data-schema")) or bool(
        {"nodes", "edges"} & set(layers)
    )

    if not generated:
        for layer_element in list(root):
            if _local_name(layer_element.tag) != "g":
                continue
            layer = str(layer_element.get("id", ""))
            for element in list(layer_element):
                uid = str(element.get("id", ""))
                if _local_name(element.tag) != "g" or not uid:
                    continue
                metadata, refs, metadata_layer = _legacy_metadata(element)
                kind = _legacy_kind(layer, metadata)
                properties: dict[str, Any] = dict(metadata)
                if refs:
                    properties["refs"] = list(refs)
                objects[uid] = {
                    "instance_id": uid,
                    "business_id": metadata.get("ObjectID") or None,
                    "name": metadata.get("ObjectName") or metadata.get("ObjectID") or uid,
                    "kind": kind,
                    "layer": layer,
                    "members": list(refs),
                    "generated": False,
                    "aggregate": kind == "station",
                    "editable": True,
                    "edit_reason": "",
                    "properties": properties,
                }
                if metadata_layer:
                    layers[layer] = metadata_layer

        business_owners: defaultdict[str, list[str]] = defaultdict(list)
        for uid, description in objects.items():
            business_id = description["business_id"]
            if business_id:
                business_owners[str(business_id)].append(uid)
        for uid, description in objects.items():
            if description["kind"] != "label":
                continue
            target = uid.removeprefix("TXT-") if uid.startswith("TXT-") else ""
            if target in objects:
                owners[uid] = target
                continue
            refs = description["members"]
            candidates = [
                candidate
                for ref in refs
                for candidate in business_owners.get(str(ref), [])
                if objects[candidate]["kind"] != "label"
            ]
            if len(set(candidates)) == 1:
                owners[uid] = candidates[0]
        return {"objects": objects, "owners": owners, "layers": layers}

    labels_by_instance: defaultdict[str, list[Any]] = defaultdict(list)
    label_container = element_by_id.get("labels")
    if label_container is not None:
        for label in list(label_container):
            label_for = str(label.get("data-label-for", ""))
            identifier = str(label.get("id", ""))
            if label_for:
                labels_by_instance[label_for].append(label)
            if identifier.startswith("label-"):
                node_id = f"node-{identifier.removeprefix('label-')}"
                node = element_by_id.get(node_id)
                if node is not None and node.get("data-node-key"):
                    labels_by_instance[str(node.get("data-node-key"))].append(label)

    semantic_to_uid: dict[str, str] = {}
    for element in root.iter():
        instance_id = str(element.get("data-node-key") or element.get("data-edge-id") or "")
        if not instance_id:
            continue
        is_node = bool(element.get("data-node-key"))
        prefix = "node" if is_node else "edge"
        uid = str(element.get("id") or _dom_id(prefix, instance_id))
        raw_kind = str(element.get("data-kind", ""))
        kind = _generated_kind(raw_kind, element)
        business_id = str(element.get("data-raw-id", "")).strip() or None
        if business_id is None and raw_kind == "display_ac_line_segment":
            business_id = str(element.get("data-source-line-segment-raw-id", "")).strip() or None
        aggregate = instance_id.startswith("derived:") or kind in {"station", "feeder"}
        label = next(iter(labels_by_instance.get(instance_id, [])), None)
        name = "".join(label.itertext()).strip() if label is not None else ""
        if not name:
            name = next(
                (
                    "".join(node.itertext()).strip()
                    for node in element.iter()
                    if _local_name(node.tag) == "text" and "".join(node.itertext()).strip()
                ),
                "",
            )
        properties = _data_properties(element)
        properties["dom_id"] = str(element.get("id")) if element.get("id") else None
        members = []
        if not is_node:
            members = [
                value
                for value in (
                    str(element.get("data-source-node", "")).strip(),
                    str(element.get("data-target-node", "")).strip(),
                )
                if value
            ]
        reason = _generated_reason(kind, instance_id, aggregate)
        objects[uid] = {
            "instance_id": instance_id,
            "business_id": business_id,
            "name": name or business_id or instance_id,
            "kind": kind,
            "layer": "nodes" if is_node else "edges",
            "members": members,
            "generated": True,
            "aggregate": aggregate,
            "editable": False,
            "edit_reason": reason,
            "properties": properties,
        }
        semantic_to_uid[instance_id] = uid
        for descendant in element.iter():
            descendant_id = str(descendant.get("id", ""))
            if descendant is not element and descendant_id:
                owners[descendant_id] = uid

    station_contract_members, node_contract_members = _semantic_contract_members(root)
    for description in objects.values():
        instance_id = str(description["instance_id"])
        business_id = str(description["business_id"] or "")
        explicit = node_contract_members.get(instance_id, [])
        station_members = station_contract_members.get(business_id, [])
        if explicit or (description["kind"] == "station" and station_members):
            description["members"] = sorted(
                set(description["members"]) | set(explicit) | set(station_members)
            )

    # Only explicit administrative ownership is membership. Electrical
    # adjacency (including trace spokes and feeder ties) is not containment.
    aggregate_members: defaultdict[str, set[str]] = defaultdict(set)
    for description in objects.values():
        if description["layer"] != "edges" or len(description["members"]) != 2:
            continue
        if description["properties"].get("kind") != "administrative_membership":
            continue
        first, second = description["members"]
        aggregate_members[first].add(second)
        aggregate_members[second].add(first)
    for description in objects.values():
        if description["aggregate"] and description["kind"] in {"station", "feeder"}:
            description["members"] = sorted(
                set(description["members"])
                | aggregate_members.get(str(description["instance_id"]), set())
            )

    # Renderer label ids encode the complete node instance key, so this remains
    # exact even when one business id appears on several trace-path occurrences.
    for instance_id, labels in labels_by_instance.items():
        owner_uid = semantic_to_uid.get(instance_id)
        if not owner_uid:
            continue
        for label in labels:
            label_id = str(label.get("id", ""))
            if label_id:
                owners[label_id] = owner_uid

    room_container = element_by_id.get("room-containers")
    if room_container is not None:
        room_members: defaultdict[str, list[str]] = defaultdict(list)
        for uid, description in objects.items():
            room_id = str(description["properties"].get("visual_room_id", ""))
            if room_id:
                room_members[room_id].append(description["instance_id"])
        for room in list(room_container):
            room_id = str(room.get("data-room-id", "")).strip()
            if not room_id:
                continue
            uid = str(room.get("id") or _dom_id("room", room_id))
            text = next(
                (
                    "".join(node.itertext()).strip()
                    for node in room.iter()
                    if _local_name(node.tag) == "text" and "".join(node.itertext()).strip()
                ),
                room_id,
            )
            members = sorted(
                set(room_members.get(room_id, []))
                | set(station_contract_members.get(room_id, []))
            )
            properties = _data_properties(room)
            properties.update({"dom_id": room.get("id"), "room_id": room_id})
            objects[uid] = {
                "instance_id": f"derived:room:{room_id}",
                "business_id": room_id,
                "name": text,
                "kind": "station",
                "layer": "room-containers",
                "members": members,
                "generated": True,
                "aggregate": True,
                "editable": False,
                "edit_reason": "生成图中的站房容器是成员聚合视图，仅供查看",
                "properties": properties,
            }
            for descendant in room.iter():
                descendant_id = str(descendant.get("id", ""))
                if descendant is not room and descendant_id:
                    owners[descendant_id] = uid

    bus_container = element_by_id.get("station-bus-rails")
    if bus_container is not None:
        bus_members: defaultdict[str, list[str]] = defaultdict(list)
        for description in objects.values():
            bus_id = str(description["properties"].get("station_bus_id", ""))
            if bus_id:
                bus_members[bus_id].append(str(description["instance_id"]))
        for rail in list(bus_container):
            bus_id = str(rail.get("data-bus-id", "")).strip()
            if not bus_id:
                continue
            uid = str(rail.get("id") or _dom_id("busbar", bus_id))
            room_id = str(rail.get("data-room-id", "")).strip()
            properties = _data_properties(rail)
            properties.update(
                {"dom_id": rail.get("id"), "bus_id": bus_id, "room_id": room_id}
            )
            objects[uid] = {
                "instance_id": bus_id,
                "business_id": None,
                "name": f"{room_id}站内母线" if room_id else bus_id,
                "kind": "busbar",
                "layer": "station-bus-rails",
                "members": sorted(set(bus_members.get(bus_id, []))),
                "generated": True,
                "aggregate": True,
                "editable": False,
                "edit_reason": "生成图中的站内母线轨道是布局聚合视图，仅供查看",
                "properties": properties,
            }

    return {"objects": objects, "owners": owners, "layers": layers}


__all__ = ["describe_objects"]
