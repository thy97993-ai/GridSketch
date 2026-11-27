"""Read-only target queries for the module-supply_trace supply-trace view.

The query surface reads the same explicit, frozen ``ProjectContext`` source as
generation.  It deliberately stays on catalog indexes and never constructs the
incidence topology merely to populate a selector.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from grid_model import CatalogEntity, EntityKey, EntityKind, GridScope

from .adapter import ContextAdapter
from .generation_api import _context, _source_paths


# Target eligibility follows SQL equipment semantics, not SVG glyph families.
# Intermediate path equipment is deliberately not filtered by this policy.
_TARGET_GROUPS = {
    "transformer": ("配网变压器", frozenset({"1703"})),
    "disconnector": ("刀闸", frozenset({"1708", "1322"})),
    "ground_disconnector": ("地刀", frozenset({"1709", "1323"})),
    "switch": ("开关", frozenset({"1705", "1706", "1720", "1321"})),
    "consumer": ("用户", frozenset({"1719"})),
    "busbar": ("母线", frozenset({"1710", "1301"})),
}
_TRANSFORMER_TYPE_CODES = _TARGET_GROUPS["transformer"][1]
_TARGET_TYPE_CODES = frozenset().union(*(codes for _, codes in _TARGET_GROUPS.values()))
TARGET_TYPE_WARNING = "TARGET_TYPE_UNSUPPORTED: 仅支持选择配网变压器、刀闸、地刀、开关、用户、母线"


def is_supported_target_type(code: object) -> bool:
    return str(code).strip() in _TARGET_TYPE_CODES


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _label(identifier: str, name: str | None) -> str:
    display_name = name or identifier
    return (
        display_name
        if display_name == identifier
        else f"{display_name}（{identifier}）"
    )


def _consensus(
    variants: Iterable[CatalogEntity], attribute: str
) -> str | None:
    values = {
        value
        for entity in variants
        if (value := _text(entity.get(attribute))) is not None
    }
    return next(iter(values)) if len(values) == 1 else None


def _consensus_name(variants: Iterable[CatalogEntity]) -> str | None:
    values = {
        name
        for entity in variants
        if (name := _text(entity.name)) is not None
    }
    return next(iter(values)) if len(values) == 1 else None


def _load_adapter(source: Mapping[str, object]) -> ContextAdapter:
    paths = _source_paths(source, "supply_trace")
    return ContextAdapter.from_context(_context(paths))


def _group_by_key(
    entities: Iterable[CatalogEntity],
) -> dict[EntityKey, tuple[CatalogEntity, ...]]:
    grouped: dict[EntityKey, list[CatalogEntity]] = defaultdict(list)
    for entity in entities:
        grouped[entity.key].append(entity)
    return {key: tuple(values) for key, values in grouped.items()}


def _unique_name_by_id(
    directory: object,
    identifiers: Iterable[str],
    *,
    scope: GridScope,
    warning_code: str,
    warnings: list[str],
) -> dict[str, str | None]:
    names: dict[str, str | None] = {}
    for identifier in sorted(set(identifiers)):
        variants = directory.all_matches(identifier, scope=scope)
        if len(variants) != 1:
            names[identifier] = None
            if variants:
                warnings.append(
                    f"{warning_code}: {identifier!r} 对应 "
                    f"{len(variants)} 条目录候选，未推测名称"
                )
            continue
        names[identifier] = _text(variants[0].name)
    return names


def _type_names(adapter: ContextAdapter) -> dict[str, str]:
    directory = adapter.context.catalog.directory(EntityKind.EQUIPMENT_TYPE)
    result: dict[str, str] = {}
    for key, variants in _group_by_key(directory.list()).items():
        if len(variants) != 1:
            continue
        name = _text(variants[0].name)
        if name is not None:
            result[key.raw_id] = name
    return result


def _observed_type_codes(adapter: ContextAdapter) -> tuple[str, ...]:
    codes = {
        code
        for entity in adapter.context.catalog.equipment.list()
        if (code := _text(entity.get("EQUIP_TYPE"))) is not None
    }
    return tuple(sorted(codes))


def _types(adapter: ContextAdapter) -> list[dict[str, str]]:
    return [
        {"id": key, "label": label}
        for key, (label, _) in _TARGET_GROUPS.items()
    ] + [
        {"id": "all", "label": "全部可选类型"},
    ]


def _feeders(
    adapter: ContextAdapter,
) -> tuple[list[dict[str, str]], list[str]]:
    directory = adapter.context.catalog.feeders
    result: list[dict[str, str]] = []
    warnings: list[str] = []
    for key, variants in _group_by_key(
        directory.list(scope=GridScope.DISTRIBUTION)
    ).items():
        if len(variants) != 1:
            warnings.append(
                "FEEDER_ID_AMBIGUOUS: 馈线 ID "
                f"{key.raw_id!r} 对应 {len(variants)} 条目录候选，已从选项中省略"
            )
            continue
        name = _text(variants[0].name) or key.raw_id
        result.append(
            {"id": key.raw_id, "name": name, "label": _label(key.raw_id, name)}
        )
    return (
        sorted(result, key=lambda item: (item["name"].casefold(), item["id"])),
        warnings,
    )


def _record(
    variants: tuple[CatalogEntity, ...],
    *,
    feeder_names: Mapping[str, str | None],
    room_names: Mapping[str, str | None],
) -> dict[str, str | None]:
    identifier = variants[0].raw_id
    name = _consensus_name(variants) or identifier
    feeder_id = _consensus(variants, "FEEDER_ID")
    room_id = _consensus(variants, "DSUBSTATION_ID")
    room_name = room_names.get(room_id) if room_id else None
    equipment_type_code = _consensus(variants, "EQUIP_TYPE")
    device_type = (
        "transformer"
        if equipment_type_code in _TRANSFORMER_TYPE_CODES
        else equipment_type_code
    )
    label = _label(identifier, name)
    if room_name:
        label = f"{label} · {room_name}"
    return {
        "id": identifier,
        "name": name,
        "label": label,
        "feeder_id": feeder_id,
        "feeder_name": feeder_names.get(feeder_id) if feeder_id else None,
        "device_type": device_type,
        "equipment_type_code": equipment_type_code,
        "room_id": room_id,
        "room_name": room_name,
    }


def _candidate_records(
    adapter: ContextAdapter,
    candidates: Mapping[EntityKey, tuple[CatalogEntity, ...]],
) -> tuple[list[dict[str, str | None]], list[str]]:
    warnings: list[str] = []
    directory = adapter.context.catalog.equipment
    accepted: dict[EntityKey, tuple[CatalogEntity, ...]] = {}
    for key, variants in candidates.items():
        all_id_matches = directory.all_matches(key.raw_id)
        if len(variants) != 1 or len(all_id_matches) != 1:
            warnings.append(
                "TARGET_ID_AMBIGUOUS: 设备 ID "
                f"{key.raw_id!r} 对应 {len(all_id_matches)} 条目录候选，未选择任意一条"
            )
            continue
        if _consensus(variants, "EQUIP_TYPE") in _TARGET_TYPE_CODES:
            accepted[key] = variants

    feeder_ids = {
        value
        for variants in accepted.values()
        if (value := _consensus(variants, "FEEDER_ID")) is not None
    }
    room_ids = {
        value
        for variants in accepted.values()
        if (value := _consensus(variants, "DSUBSTATION_ID")) is not None
    }
    catalog = adapter.context.catalog
    feeder_names = _unique_name_by_id(
        catalog.feeders,
        feeder_ids,
        scope=GridScope.DISTRIBUTION,
        warning_code="FEEDER_REFERENCE_AMBIGUOUS",
        warnings=warnings,
    )
    room_names = _unique_name_by_id(
        catalog.directory(EntityKind.ROOM),
        room_ids,
        scope=GridScope.DISTRIBUTION,
        warning_code="ROOM_REFERENCE_AMBIGUOUS",
        warnings=warnings,
    )
    records = [
        _record(
            variants,
            feeder_names=feeder_names,
            room_names=room_names,
        )
        for _, variants in sorted(
            accepted.items(),
            key=lambda item: (
                (_consensus_name(item[1]) or item[0].raw_id).casefold(),
                item[0].raw_id,
                item[0].scope.value,
            ),
        )
    ]
    return records, warnings


def _query_devices(
    adapter: ContextAdapter, query: Mapping[str, object]
) -> dict[str, object]:
    feeder_id = _text(query.get("feeder_id"))
    if feeder_id is None:
        raise ValueError("query.feeder_id is required for devices mode")
    device_type = _text(query.get("device_type"))
    if device_type is None:
        raise ValueError("query.device_type is required for devices mode")
    search = (_text(query.get("search")) or "").casefold()

    grouped = _group_by_key(
        adapter.context.catalog.equipment.list(scope=GridScope.DISTRIBUTION)
    )
    candidates: dict[EntityKey, tuple[CatalogEntity, ...]] = {}
    for key, variants in grouped.items():
        variant_feeders = {
            value
            for entity in variants
            if (value := _text(entity.get("FEEDER_ID"))) is not None
        }
        if feeder_id not in variant_feeders:
            continue
        variant_types = {
            value
            for entity in variants
            if (value := _text(entity.get("EQUIP_TYPE"))) is not None
        }
        if device_type in _TARGET_GROUPS:
            if not variant_types.intersection(_TARGET_GROUPS[device_type][1]):
                continue
        elif device_type != "all" and device_type not in variant_types:
            continue
        name = _consensus_name(variants) or key.raw_id
        if search and search not in key.raw_id.casefold() and search not in name.casefold():
            continue
        candidates[key] = variants

    targets, warnings = _candidate_records(adapter, candidates)
    return {"targets": targets, "warnings": warnings}


def _query_locate(
    adapter: ContextAdapter, query: Mapping[str, object]
) -> dict[str, object]:
    device_id = _text(query.get("device_id"))
    if device_id is None:
        raise ValueError("query.device_id is required for locate mode")
    matches = adapter.context.catalog.equipment.all_matches(device_id)
    if not matches:
        return {
            "targets": [],
            "warnings": [
                f"TARGET_NOT_FOUND: 未找到设备 ID {device_id!r}"
            ],
        }
    grouped = _group_by_key(matches)
    targets, warnings = _candidate_records(adapter, grouped)
    if not targets and len(matches) == 1 and _text(matches[0].get("EQUIP_TYPE")) not in _TARGET_TYPE_CODES:
        warnings.append(TARGET_TYPE_WARNING)
    return {"targets": targets, "warnings": warnings}


def query_targets(source: dict, query: dict) -> dict:
    """Query supply_trace selector choices from an explicit frozen model source."""

    if not isinstance(source, dict):
        raise ValueError("source must be an object")
    if not isinstance(query, dict):
        raise ValueError("query must be an object")
    mode = _text(query.get("mode"))
    if mode not in {"feeders", "devices", "locate"}:
        raise ValueError(f"unsupported target query mode {mode!r}")

    adapter = _load_adapter(source)
    if mode == "feeders":
        feeders, warnings = _feeders(adapter)
        return {"feeders": feeders, "types": _types(adapter), "warnings": warnings}
    if mode == "devices":
        return _query_devices(adapter, query)
    return _query_locate(adapter, query)


__all__ = ["query_targets"]
