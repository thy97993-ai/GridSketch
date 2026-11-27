"""Build a deterministic switch-state overlay from canonical ``JBS_PWREAL``."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from grid_model import SwitchState

from .adapter import ContextAdapter
from .models import (
    Diagnostic,
    DiagnosticSeverity,
    EquipmentOperatingState,
    EquipmentState,
    IncidenceTopology,
    NodeKind,
    NodeScope,
    OperatingBasis,
    OperatingSnapshot,
    TopologyNode,
)


# Equipment type codes are read from the input without automatic recoding.
SWITCH_TYPE_CODES = frozenset(
    {"1312", "1705", "1706", "1707", "1708", "1709", "1321", "1322"}
)
SWITCH_TYPE_KEYWORDS = ("断路器", "开关", "刀闸", "隔离")


def _text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    return str(value)


def _row_id(row: object) -> str:
    return str(getattr(row, "raw_row_id", "unknown-row"))


def _state(value: object) -> tuple[EquipmentState, str]:
    if isinstance(value, SwitchState):
        raw = value.value
    elif value is None:
        raw = SwitchState.UNKNOWN.value
    else:
        raw = str(value).strip().upper()
    if raw == SwitchState.OPEN.value:
        return EquipmentState.OPEN, raw
    if raw == SwitchState.CLOSED.value:
        return EquipmentState.CLOSED, raw
    return EquipmentState.UNKNOWN, raw or SwitchState.UNKNOWN.value


def _is_switch_node(node: TopologyNode, telemetry_ids: set[str]) -> bool:
    if node.key.kind is not NodeKind.EQUIPMENT:
        return False
    if (
        node.key.scope is NodeScope.DISTRIBUTION
        and node.key.raw_id in telemetry_ids
    ):
        return True
    if node.equipment_type_code in SWITCH_TYPE_CODES:
        return True
    # 1720 is a container for child switch devices in this dataset. It has no
    # terminal incidence of its own and must not become an extra conducting
    # switch merely because its dictionary name contains “开关”.
    if node.equipment_type_code == "1720":
        return False
    type_name = node.equipment_type_name or ""
    return any(keyword in type_name for keyword in SWITCH_TYPE_KEYWORDS)


def _latest_rows(rows: tuple[object, ...]) -> tuple[object, ...]:
    dated = tuple(
        row for row in rows if isinstance(row.get("DATA_DATE"), datetime)
    )
    if not dated:
        return rows
    latest = max(row.get("DATA_DATE") for row in dated)
    return tuple(row for row in dated if row.get("DATA_DATE") == latest)


def _telemetry_rows(
    adapter: ContextAdapter,
) -> dict[str, tuple[object, ...]]:
    grouped: dict[str, list[object]] = defaultdict(list)
    for row in adapter.rows("JBS_PWREAL"):
        equipment_id = _text(row.get("TRAN_ID"))
        if equipment_id is not None:
            grouped[equipment_id].append(row)
    return {
        equipment_id: _latest_rows(tuple(rows))
        for equipment_id, rows in grouped.items()
    }


def _explicit_state(
    node: TopologyNode,
    rows: tuple[object, ...],
) -> tuple[EquipmentOperatingState, Diagnostic | None]:
    observations = tuple(_state(row.get("POINT")) for row in rows)
    effective_values = {value for value, _ in observations}
    raw_values = tuple(sorted({raw for _, raw in observations}))
    row_ids = tuple(_row_id(row) for row in rows)
    timestamps = tuple(
        value
        for row in rows
        if isinstance((value := row.get("DATA_DATE")), datetime)
    )
    observation_time = max(timestamps) if timestamps else None

    if len(effective_values) > 1:
        state = EquipmentOperatingState(
            equipment_key=node.key,
            state=EquipmentState.UNKNOWN,
            basis=OperatingBasis.TELEMETRY_CONFLICT,
            assumed=False,
            observation_time=observation_time,
            source_row_ids=row_ids,
            raw_states=raw_values,
        )
        return state, Diagnostic(
            code="LATEST_SWITCH_TELEMETRY_CONFLICT",
            severity=DiagnosticSeverity.ERROR,
            subject=node.key.stable_id,
            message=(
                "latest canonical PWREAL rows disagree; effective state remains unknown"
            ),
            source_row_ids=row_ids,
        )

    effective = (
        next(iter(effective_values))
        if effective_values
        else EquipmentState.UNKNOWN
    )
    state = EquipmentOperatingState(
        equipment_key=node.key,
        state=effective,
        basis=OperatingBasis.TELEMETRY,
        assumed=False,
        observation_time=observation_time,
        source_row_ids=row_ids,
        raw_states=raw_values,
    )
    if effective is EquipmentState.UNKNOWN:
        return state, Diagnostic(
            code="LATEST_SWITCH_TELEMETRY_UNKNOWN",
            severity=DiagnosticSeverity.WARNING,
            subject=node.key.stable_id,
            message=(
                "switch has a PWREAL record but its latest POINT is unknown; "
                "the no-telemetry default must not be applied"
            ),
            source_row_ids=row_ids,
        )
    return state, None


def _default_state(node):
    state = EquipmentOperatingState(
        equipment_key=node.key, state=EquipmentState.UNKNOWN,
        basis=OperatingBasis.NO_TELEMETRY, assumed=False,
        observation_time=None, source_row_ids=(), raw_states=(),
    )
    return state, Diagnostic(
        code="SWITCH_NO_TELEMETRY", severity=DiagnosticSeverity.WARNING,
        subject=node.key.stable_id,
        message="Switch state is unknown because no telemetry was supplied.",
    )


def build_operating_snapshot(
    adapter: ContextAdapter,
    topology: IncidenceTopology,
) -> OperatingSnapshot:
    """Overlay latest canonical switch states without mutating the topology.

    The five cases remain auditable through ``state``, ``basis`` and
    ``assumed``: explicit open, explicit closed, explicit unknown, same-time
    conflict, and no-telemetry default closed.
    """

    if topology.dataset_fingerprint != adapter.dataset_fingerprint:
        raise ValueError("adapter and topology use different dataset fingerprints")

    telemetry = _telemetry_rows(adapter)
    telemetry_ids = set(telemetry)
    distribution_equipment_ids = {
        node.key.raw_id
        for node in topology.nodes
        if node.key.kind is NodeKind.EQUIPMENT
        and node.key.scope is NodeScope.DISTRIBUTION
    }
    diagnostics: list[Diagnostic] = []
    for equipment_id in sorted(telemetry_ids - distribution_equipment_ids):
        rows = telemetry[equipment_id]
        diagnostics.append(
            Diagnostic(
                code="PWREAL_EQUIPMENT_NOT_IN_TOPOLOGY",
                severity=DiagnosticSeverity.WARNING,
                subject=f"pwreal:{equipment_id}",
                message=(
                    "canonical PWREAL equipment is absent from the distribution "
                    "topology; no state is attached"
                ),
                source_row_ids=tuple(_row_id(row) for row in rows),
                raw_target_id=equipment_id,
            )
        )

    states: list[EquipmentOperatingState] = []
    for node in topology.nodes:
        if not _is_switch_node(node, telemetry_ids):
            continue
        rows = (
            telemetry.get(node.key.raw_id)
            if node.key.scope is NodeScope.DISTRIBUTION
            else None
        )
        if rows:
            state, diagnostic = _explicit_state(node, rows)
        else:
            state, diagnostic = _default_state(node)
        states.append(state)
        if diagnostic is not None:
            diagnostics.append(diagnostic)

    states.sort(
        key=lambda item: (
            item.equipment_key.scope.value,
            item.equipment_key.raw_id,
        )
    )
    explicit_times = tuple(
        item.observation_time
        for item in states
        if item.observation_time is not None
    )
    diagnostics.sort(
        key=lambda item: (
            item.severity.value,
            item.code,
            item.subject,
            item.source_row_ids,
        )
    )
    return OperatingSnapshot(
        dataset_fingerprint=adapter.dataset_fingerprint,
        observation_time=max(explicit_times) if explicit_times else None,
        equipment_states=tuple(states),
        diagnostics=tuple(diagnostics),
    )
