"""Task-neutral operating-state facts derived from canonical switch telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping

from .canonical import SwitchState
from .catalog import GridScope
from .models import JsonModel


DISTRIBUTION_SWITCH_TYPE_CODES = frozenset({"1705", "1706", "1708", "1709"})


@dataclass(frozen=True)
class SwitchOperatingState(JsonModel):
    """One effective state with enough provenance to distinguish assumptions."""

    equipment_id: str
    operating_state: str
    state_source: str
    assumed: bool
    conflict: bool
    observation_time: str | None
    source_row_ids: tuple[str, ...]
    raw_values: tuple[str, ...]
    source_references: tuple[str, ...] = ()


def _row_id(row: object) -> str:
    return str(getattr(row, "raw_row_id", "") or "").strip()


def _explicit_override(
    equipment_id: str,
    override: Mapping[str, Any] | None,
) -> SwitchOperatingState | None:
    if override is None:
        return None
    state = str(
        override.get("operating_state") or override.get("state") or ""
    ).strip().casefold()
    source = str(
        override.get("state_source") or override.get("source") or ""
    ).strip()
    action_id = str(override.get("action_id") or "").strip()
    plan_id = str(override.get("plan_id") or "").strip()
    if not source and action_id and plan_id:
        source = "accepted_operational_state_action"
    if bool(override.get("conflict", False)) or state not in {"open", "closed"} or not source:
        return SwitchOperatingState(
            equipment_id=equipment_id,
            operating_state="unknown",
            state_source=(
                "conflicting_operational_state_override"
                if bool(override.get("conflict", False))
                else "invalid_operational_state_override"
            ),
            assumed=False,
            conflict=True,
            observation_time=None,
            source_row_ids=(),
            raw_values=(state,) if state else (),
            source_references=tuple(value for value in (action_id, plan_id) if value),
        )
    return SwitchOperatingState(
        equipment_id=equipment_id,
        operating_state=state,
        state_source=source,
        assumed=bool(override.get("assumed", False)),
        conflict=False,
        observation_time=(
            str(override.get("observation_time"))
            if override.get("observation_time") is not None
            else None
        ),
        source_row_ids=tuple(
            str(value) for value in override.get("source_row_ids", ()) if str(value)
        ),
        raw_values=tuple(
            str(value) for value in override.get("raw_values", ()) if str(value)
        ),
        source_references=tuple(value for value in (action_id, plan_id) if value),
    )


def resolve_switch_operating_state_rows(
    equipment_id: str,
    rows: Iterable[object],
    *,
    operational_state_override: Mapping[str, Any] | None = None,
) -> SwitchOperatingState:
    """Resolve latest canonical POINT rows without hiding invalid or conflicting data."""

    equipment_id = str(equipment_id).strip()
    override = _explicit_override(equipment_id, operational_state_override)
    if override is not None:
        return override

    selected = tuple(rows)
    if not selected:
        return SwitchOperatingState(
            equipment_id=equipment_id,
            operating_state="unknown",
            state_source="no_telemetry",
            assumed=False,
            conflict=False,
            observation_time=None,
            source_row_ids=(),
            raw_values=(),
        )

    timestamps = tuple(
        value
        for row in selected
        for value in (row.get("DATA_DATE"),)
        if isinstance(value, datetime)
    )
    latest_time = max(timestamps) if timestamps else None
    latest_rows = tuple(
        row
        for row in selected
        if latest_time is None or row.get("DATA_DATE") == latest_time
    )
    observed = tuple(row.get("POINT") for row in latest_rows)
    explicit_states = {
        value for value in observed if value in {SwitchState.OPEN, SwitchState.CLOSED}
    }
    invalid = any(
        value not in {SwitchState.OPEN, SwitchState.CLOSED} for value in observed
    )
    conflict = len(explicit_states) > 1 or (bool(explicit_states) and invalid)
    if conflict:
        operating_state = "unknown"
        source = "conflicting_telemetry"
    elif invalid or not explicit_states:
        operating_state = "unknown"
        source = "invalid_telemetry"
    else:
        operating_state = (
            "open" if next(iter(explicit_states)) == SwitchState.OPEN else "closed"
        )
        source = "telemetry"
    return SwitchOperatingState(
        equipment_id=equipment_id,
        operating_state=operating_state,
        state_source=source,
        assumed=False,
        conflict=conflict,
        observation_time=(
            latest_time.isoformat(sep=" ") if latest_time is not None else None
        ),
        source_row_ids=tuple(value for row in latest_rows if (value := _row_id(row))),
        raw_values=tuple(sorted({str(value) for value in observed})),
    )


def resolve_distribution_switch_operating_states(
    context: object,
    *,
    equipment_ids: Iterable[str] | None = None,
    operational_state_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, SwitchOperatingState]:
    """Resolve requested distribution switches through ``ProjectContext`` indexes."""

    context.assert_ready()
    requested = None if equipment_ids is None else {str(value) for value in equipment_ids}
    overrides = operational_state_overrides or {}
    table = context.tables.find("JBS_PWREAL")
    result: dict[str, SwitchOperatingState] = {}
    for equipment in context.catalog.equipment.list(scope=GridScope.DISTRIBUTION):
        equipment_id = equipment.raw_id
        if requested is not None and equipment_id not in requested:
            continue
        type_code = str(equipment.get("EQUIP_TYPE") or "").strip()
        if type_code not in DISTRIBUTION_SWITCH_TYPE_CODES:
            continue
        if table is None:
            override = overrides.get(equipment_id)
            if override is not None:
                result[equipment_id] = resolve_switch_operating_state_rows(
                    equipment_id,
                    (),
                    operational_state_override=override,
                )
            else:
                result[equipment_id] = SwitchOperatingState(
                    equipment_id=equipment_id,
                    operating_state="unknown",
                    state_source="telemetry_table_missing",
                    assumed=False,
                    conflict=False,
                    observation_time=None,
                    source_row_ids=(),
                    raw_values=(),
                )
            continue
        rows = tuple(
            table.row(key.row_index)
            for key in context.relations.pwreal_rows_by_equipment(equipment.key)
        )
        result[equipment_id] = resolve_switch_operating_state_rows(
            equipment_id,
            rows,
            operational_state_override=overrides.get(equipment_id),
        )
    return result


__all__ = [
    "DISTRIBUTION_SWITCH_TYPE_CODES",
    "SwitchOperatingState",
    "resolve_distribution_switch_operating_states",
    "resolve_switch_operating_state_rows",
]
