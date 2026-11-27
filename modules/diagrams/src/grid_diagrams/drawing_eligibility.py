"""Classify roomless equipment before feeder-level layout and routing.

The complete :class:`~grid_diagrams.diagrams.DiagramSpec` and source
``DisplayGraph`` remain untouched.  The drawable projection distinguishes
deferred anomaly equipment, which remains visible without connections, from
assets that are outside the electrical-SVG scope.  No synthetic bypass edge is
created.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping

from .diagrams import (
    DiagramEdge,
    DiagramNode,
    DiagramSpec,
    DisplayGraph,
    RoomMembershipResolution,
    build_room_groups,
    resolve_room_memberships,
)


DRAWING_ELIGIBILITY_SCHEMA_VERSION = "drawing-eligibility-v1"

# Assets whose normal semantic role is on the feeder side.  They do not need a
# station-room adjudication merely because DSUBSTATION_ID is NULL.
CLEAR_EXTERNAL_TYPE_CODES = frozenset({"1702", "1714", "1719"})

# Type-wide exclusions are limited to assets whose confirmed role is outside
# the four electrical SVG categories.  Type 1714 is a zero-terminal physical
# support asset and remains available in the complete model and audit evidence.
ELECTRICAL_SVG_EXCLUDED_TYPE_CODES = frozenset({"1714"})

# The normative SVG corpus contains no standalone CurrentTransformer instance.
# Exclude only source-isolated CT records; a future CT with real display-graph
# connectivity remains eligible for ordinary per-device adjudication.
SOURCE_ISOLATED_NON_NORMATIVE_TYPE_CODES = frozenset({"1313"})

# Current project rules require an explicit station-room assignment for these
# model classes.  A conflicting explicit upstream exemption is not discarded;
# it is surfaced as insufficient/conflicting evidence instead.
ROOM_REQUIRED_TYPE_CODES = frozenset({"1710", "1720"})

# These classes have both legitimate outdoor and station-internal forms.  They
# must be adjudicated per device, not by a type-wide NULL-room rule.
LOCATION_VARIABLE_TYPE_CODES = frozenset(
    {"1703", "1705", "1706", "1707", "1708", "1709", "1328", "1313", "1713"}
)

# Standard inline series devices with exactly two electrical terminals.  Shunt
# devices (1709/1323), transformers, and three-terminal composite switches are
# deliberately excluded from this cardinality rule.
TWO_TERMINAL_SERIAL_TYPE_CODES = frozenset(
    {"1705", "1706", "1707", "1708", "1321", "1322"}
)

_EXTERNAL_NULL_CODES = frozenset(
    {
        "PWROOM_NOT_APPLICABLE_OUTSIDE_CONTAINER",
        "PWROOM_NULL_SUPPORTED_BY_SCHEMA_AND_TYPE_EVIDENCE",
    }
)
_ROOM_REQUIRED_CODES = frozenset(
    {
        "PWROOM_REQUIRED_FOR_EQUIPMENT_TYPE",
        "PWROOM_ABSENT_LEFT_NULL",
        "BUSBAR_PWROOM_OWNERSHIP_UNRESOLVED",
    }
)
_ROOM_ATTRIBUTE_KEYS = (
    "visual_room_id",
    "room_id",
    "container_room_id",
    "parent_room_id",
    "composite_room_id",
)


class OutdoorEquipmentClassification(str, Enum):
    """Final classification for one roomless equipment node.

    ``IN_ROOM`` and ``STRUCTURAL_DERIVED`` are bookkeeping states so every
    source display node is covered.  Every roomless equipment node ends in one
    of the three business outcomes below them.
    """

    IN_ROOM = "IN_ROOM"
    STRUCTURAL_DERIVED = "STRUCTURAL_DERIVED"
    PROJECTION_INCOMPLETE = "PROJECTION_INCOMPLETE"
    CONFIRMED_EXTERNAL = "CONFIRMED_EXTERNAL"
    ROOM_REQUIRED_BUT_UNASSIGNED = "ROOM_REQUIRED_BUT_UNASSIGNED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class DrawingDisposition(str, Enum):
    DRAW = "draw"
    DRAW_REVIEW = "draw_review"
    DEFER = "defer"
    EXCLUDE = "exclude"


def _tuple_of_strings(value: object) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable):
        return tuple(str(item) for item in value if item not in (None, ""))
    return (str(value),)


@dataclass(frozen=True)
class DrawingEligibilityEvidence:
    """Final upstream room-adjudication facts for one display node.

    Historical evidence codes are never treated as a final status on their
    own.  Decisive classifications also require the final problem/candidate
    state and the final ``missing_fields``/``blocking_reasons`` contract.
    """

    node_id: str
    problem_existence: str = "unassessed"
    candidate_status: str = ""
    selected_room_id: str | None = None
    missing_fields: tuple[str, ...] = ()
    blocking_reasons: tuple[str, ...] = ()
    evidence_codes: tuple[str, ...] = ()
    source: str = "unspecified"
    dataset_fingerprint: str | None = None
    context_version: str | None = None
    adjudicated_classification: str = ""
    drawing_disposition: str = ""
    adjudication_reason_code: str = ""
    component_id: str = ""

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("drawing eligibility evidence requires a node ID")
        object.__setattr__(self, "missing_fields", _tuple_of_strings(self.missing_fields))
        object.__setattr__(
            self, "blocking_reasons", _tuple_of_strings(self.blocking_reasons)
        )
        object.__setattr__(self, "evidence_codes", _tuple_of_strings(self.evidence_codes))

    @classmethod
    def from_mapping(
        cls,
        node_id: str,
        values: Mapping[str, object],
    ) -> "DrawingEligibilityEvidence":
        selected_values = values.get("selected_values")
        selected_room_id = values.get("selected_room_id")
        if isinstance(selected_values, Mapping):
            selected_room_id = selected_values.get("DSUBSTATION_ID", selected_room_id)
        return cls(
            node_id=node_id,
            problem_existence=str(values.get("problem_existence") or "unassessed"),
            candidate_status=str(values.get("candidate_status") or values.get("status") or ""),
            selected_room_id=(
                str(selected_room_id) if selected_room_id not in (None, "") else None
            ),
            missing_fields=_tuple_of_strings(values.get("missing_fields")),
            blocking_reasons=_tuple_of_strings(values.get("blocking_reasons")),
            evidence_codes=_tuple_of_strings(values.get("evidence_codes")),
            source=str(values.get("source") or "mapping"),
            dataset_fingerprint=(
                str(values["dataset_fingerprint"])
                if values.get("dataset_fingerprint") not in (None, "")
                else None
            ),
            context_version=(
                str(values["context_version"])
                if values.get("context_version") not in (None, "")
                else None
            ),
            adjudicated_classification=str(
                values.get("adjudicated_classification")
                or values.get("room_eligibility_status")
                or ""
            ),
            drawing_disposition=str(values.get("drawing_disposition") or ""),
            adjudication_reason_code=str(
                values.get("adjudication_reason_code")
                or values.get("reason_code")
                or ""
            ),
            component_id=str(values.get("component_id") or ""),
        )


@dataclass(frozen=True)
class DrawingEligibilityDecision:
    node_id: str
    raw_id: str
    node_kind: str
    equipment_type_code: str | None
    classification: OutdoorEquipmentClassification
    disposition: DrawingDisposition
    reason_code: str
    evidence_source: str
    evidence_codes: tuple[str, ...] = ()
    semantic_neighbor_node_ids: tuple[str, ...] = ()
    candidate_room_ids: tuple[str, ...] = ()
    component_id: str = ""
    model_terminal_count: int | None = None

    def to_metadata(self) -> Mapping[str, object]:
        return {
            "node_id": self.node_id,
            "raw_id": self.raw_id,
            "node_kind": self.node_kind,
            "equipment_type_code": self.equipment_type_code,
            "classification": self.classification.value,
            "disposition": self.disposition.value,
            "reason_code": self.reason_code,
            "evidence_source": self.evidence_source,
            "evidence_codes": self.evidence_codes,
            "semantic_neighbor_node_ids": self.semantic_neighbor_node_ids,
            "candidate_room_ids": self.candidate_room_ids,
            "component_id": self.component_id,
            "model_terminal_count": self.model_terminal_count,
        }


@dataclass(frozen=True)
class DeferredDisplayEdge:
    edge_id: str
    reason_code: str
    incident_deferred_node_ids: tuple[str, ...] = ()
    lineage_deferred_object_ids: tuple[str, ...] = ()
    incident_excluded_node_ids: tuple[str, ...] = ()
    lineage_excluded_object_ids: tuple[str, ...] = ()

    def to_metadata(self) -> Mapping[str, object]:
        return {
            "edge_id": self.edge_id,
            "reason_code": self.reason_code,
            "incident_deferred_node_ids": self.incident_deferred_node_ids,
            "lineage_deferred_object_ids": self.lineage_deferred_object_ids,
            "incident_excluded_node_ids": self.incident_excluded_node_ids,
            "lineage_excluded_object_ids": self.lineage_excluded_object_ids,
        }


@dataclass(frozen=True)
class DrawingProjectionBundle:
    source_display_graph: DisplayGraph
    drawable_display_graph: DisplayGraph
    node_decisions: tuple[DrawingEligibilityDecision, ...]
    deferred_edges: tuple[DeferredDisplayEdge, ...]
    retained_review_node_ids: tuple[str, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_decisions", tuple(self.node_decisions))
        object.__setattr__(self, "deferred_edges", tuple(self.deferred_edges))
        object.__setattr__(
            self, "retained_review_node_ids", tuple(self.retained_review_node_ids)
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def deferred_node_ids(self) -> tuple[str, ...]:
        return tuple(
            item.node_id
            for item in self.node_decisions
            if item.disposition is DrawingDisposition.DEFER
        )

    @property
    def excluded_node_ids(self) -> tuple[str, ...]:
        return tuple(
            item.node_id
            for item in self.node_decisions
            if item.disposition is DrawingDisposition.EXCLUDE
        )

    @property
    def excluded_edge_ids(self) -> tuple[str, ...]:
        return tuple(
            item.edge_id
            for item in self.deferred_edges
            if item.incident_excluded_node_ids
            or item.lineage_excluded_object_ids
        )

    def to_metadata(self, *, include_decisions: bool = True) -> Mapping[str, object]:
        result: dict[str, object] = dict(self.metadata)
        result.update(
            {
                "deferred_node_ids": self.deferred_node_ids,
                "excluded_node_ids": self.excluded_node_ids,
                "excluded_edge_ids": self.excluded_edge_ids,
                "deferred_edges": tuple(item.to_metadata() for item in self.deferred_edges),
                "withheld_edges": tuple(item.to_metadata() for item in self.deferred_edges),
                "retained_review_node_ids": self.retained_review_node_ids,
            }
        )
        if include_decisions:
            result["node_decisions"] = tuple(
                item.to_metadata() for item in self.node_decisions
            )
        return MappingProxyType(result)


def _usable_room_id(node: DiagramNode) -> str | None:
    for key in _ROOM_ATTRIBUTE_KEYS[:2]:
        value = node.attributes.get(key)
        if value not in (None, ""):
            room_id = str(value).strip()
            if room_id:
                return room_id
    return None


def _type_code(node: DiagramNode) -> str | None:
    value = node.attributes.get("equipment_type_code")
    if value in (None, "") and node.kind == "equipment":
        value = node.symbol_key
    return str(value).strip() if value not in (None, "") else None


def _coerce_evidence_map(
    values: Mapping[str, DrawingEligibilityEvidence | Mapping[str, object]] | None,
) -> Mapping[str, DrawingEligibilityEvidence]:
    result: dict[str, DrawingEligibilityEvidence] = {}
    for node_id, value in (values or {}).items():
        key = str(node_id)
        result[key] = (
            value
            if isinstance(value, DrawingEligibilityEvidence)
            else DrawingEligibilityEvidence.from_mapping(key, value)
        )
    return MappingProxyType(result)


def _semantic_neighbors(
    node_id: str,
    *,
    adjacency: Mapping[str, set[str]],
    nodes_by_id: Mapping[str, DiagramNode],
) -> tuple[str, ...]:
    """Return equipment peers, looking through one structural junction hop."""

    result = set(adjacency.get(node_id, ()))
    for neighbor_id in tuple(result):
        neighbor = nodes_by_id[neighbor_id]
        if neighbor.kind in {"connectivity_node", "terminal"}:
            result.update(adjacency.get(neighbor_id, ()))
    result.discard(node_id)
    return tuple(sorted(result))


def _evidence_is_stale(
    evidence: DrawingEligibilityEvidence,
    spec: DiagramSpec,
) -> bool:
    return bool(
        (
            evidence.dataset_fingerprint
            and evidence.dataset_fingerprint != spec.dataset_fingerprint
        )
        or (
            evidence.context_version
            and evidence.context_version != spec.context_version
        )
    )


def _explicit_evidence_result(
    evidence: DrawingEligibilityEvidence | None,
    spec: DiagramSpec,
) -> tuple[OutdoorEquipmentClassification, str] | None:
    if evidence is None:
        return None
    if _evidence_is_stale(evidence, spec):
        return (
            OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
            "STALE_UPSTREAM_EVIDENCE",
        )

    adjudicated = evidence.adjudicated_classification.strip().upper()
    if adjudicated:
        try:
            classification = OutdoorEquipmentClassification(adjudicated)
        except ValueError:
            return (
                OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
                "INVALID_COMPONENT_ADJUDICATION",
            )
        return (
            classification,
            evidence.adjudication_reason_code or "COMPONENT_ADJUDICATION",
        )

    codes = set(evidence.evidence_codes)
    missing = set(evidence.missing_fields)
    blocking = set(evidence.blocking_reasons)
    problem = evidence.problem_existence.casefold()
    status = evidence.candidate_status.casefold()

    external_closed = bool(codes & _EXTERNAL_NULL_CODES) and not blocking and (
        "DSUBSTATION_ID" not in missing
    ) and status in {
        "selected_best",
        "equivalent_best_canonicalized",
        "applied",
    }
    required_open = bool(
        problem == "confirmed"
        and (
            "DSUBSTATION_ID" in missing
            or bool(codes & _ROOM_REQUIRED_CODES)
            or bool(blocking & _ROOM_REQUIRED_CODES)
        )
    )

    if external_closed and required_open:
        return (
            OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
            "CONFLICTING_UPSTREAM_ROOM_EVIDENCE",
        )
    if external_closed:
        return (
            OutdoorEquipmentClassification.CONFIRMED_EXTERNAL,
            "UPSTREAM_NULL_ROOM_RESOLVED",
        )
    if evidence.selected_room_id:
        return (
            OutdoorEquipmentClassification.ROOM_REQUIRED_BUT_UNASSIGNED,
            "UPSTREAM_ROOM_SELECTED_NOT_APPLIED",
        )
    if required_open:
        return (
            OutdoorEquipmentClassification.ROOM_REQUIRED_BUT_UNASSIGNED,
            "UPSTREAM_ROOM_REQUIREMENT_CONFIRMED",
        )
    if problem in {"insufficient", "blocked"} or blocking or missing:
        return (
            OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
            "UPSTREAM_ROOM_EVIDENCE_NOT_CLOSED",
        )
    return None


def _node_room_candidates(node: DiagramNode) -> tuple[str, ...]:
    result: set[str] = set()
    for key in _ROOM_ATTRIBUTE_KEYS[2:]:
        value = node.attributes.get(key)
        if value not in (None, ""):
            result.add(str(value))
    for key in ("candidate_room_ids", "station_room_candidate_ids"):
        result.update(_tuple_of_strings(node.attributes.get(key)))
    return tuple(sorted(result))


def _decision(
    node: DiagramNode,
    *,
    classification: OutdoorEquipmentClassification,
    reason_code: str,
    evidence: DrawingEligibilityEvidence | None,
    semantic_neighbors: tuple[str, ...] = (),
    candidate_rooms: tuple[str, ...] = (),
    disposition_override: DrawingDisposition | None = None,
    model_terminal_count: int | None = None,
    allow_evidence_disposition_override: bool = True,
) -> DrawingEligibilityDecision:
    disposition = {
        OutdoorEquipmentClassification.ROOM_REQUIRED_BUT_UNASSIGNED: (
            DrawingDisposition.DEFER
        ),
        OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE: (
            DrawingDisposition.DRAW_REVIEW
        ),
        OutdoorEquipmentClassification.PROJECTION_INCOMPLETE: (
            DrawingDisposition.DEFER
        ),
    }.get(classification, DrawingDisposition.DRAW)
    if (
        node.kind == "equipment"
        and evidence is not None
        and evidence.drawing_disposition
        and allow_evidence_disposition_override
    ):
        try:
            disposition = DrawingDisposition(evidence.drawing_disposition.casefold())
        except ValueError:
            classification = OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE
            disposition = DrawingDisposition.DRAW_REVIEW
            reason_code = "INVALID_COMPONENT_DRAWING_DISPOSITION"
    if disposition_override is not None:
        disposition = disposition_override
    return DrawingEligibilityDecision(
        node_id=node.node_id,
        raw_id=node.raw_id,
        node_kind=node.kind,
        equipment_type_code=_type_code(node),
        classification=classification,
        disposition=disposition,
        reason_code=reason_code,
        evidence_source=evidence.source if evidence is not None else "display_graph",
        evidence_codes=evidence.evidence_codes if evidence is not None else (),
        semantic_neighbor_node_ids=semantic_neighbors,
        candidate_room_ids=candidate_rooms,
        component_id=evidence.component_id if evidence is not None else "",
        model_terminal_count=model_terminal_count,
    )


def _model_terminal_counts(spec: DiagramSpec) -> Mapping[str, int]:
    """Return physical model-terminal counts when the spec carries that model."""

    nodes_by_id = {node.node_id: node for node in spec.nodes}
    equipment_ids = {
        node.node_id for node in spec.nodes if node.kind == "equipment"
    }
    terminal_ids_by_equipment = {
        node_id: set() for node_id in equipment_ids
    }
    terminal_topology_present = False
    for edge in spec.edges:
        if not edge.physical or edge.kind != "equipment_terminal":
            continue
        source = nodes_by_id.get(edge.source)
        target = nodes_by_id.get(edge.target)
        if source is None or target is None:
            continue
        if source.kind == "equipment" and target.kind == "terminal":
            equipment_id, terminal_id = source.node_id, target.node_id
        elif target.kind == "equipment" and source.kind == "terminal":
            equipment_id, terminal_id = target.node_id, source.node_id
        else:
            continue
        terminal_topology_present = True
        terminal_ids_by_equipment[equipment_id].add(terminal_id)
    if not terminal_topology_present:
        return {}
    return {
        node_id: len(terminal_ids)
        for node_id, terminal_ids in terminal_ids_by_equipment.items()
    }


def _serial_terminal_boundary_records(
    spec: DiagramSpec,
) -> tuple[Mapping[str, object], ...]:
    """Identify raw free terminal sides without inferring a missing neighbor."""

    nodes_by_id = {node.node_id: node for node in spec.nodes}
    terminal_owner: dict[str, str] = {}
    owner_terminals: dict[str, set[str]] = {}
    terminal_connectivities: dict[str, set[str]] = {}
    for edge in spec.edges:
        if not edge.physical:
            continue
        source = nodes_by_id.get(edge.source)
        target = nodes_by_id.get(edge.target)
        if source is None or target is None:
            continue
        if edge.kind in {"equipment_terminal", "line_end_terminal"}:
            if source.kind in {"equipment", "line_end"} and target.kind == "terminal":
                owner_id, terminal_id = source.node_id, target.node_id
            elif target.kind in {"equipment", "line_end"} and source.kind == "terminal":
                owner_id, terminal_id = target.node_id, source.node_id
            else:
                continue
            terminal_owner[terminal_id] = owner_id
            owner_terminals.setdefault(owner_id, set()).add(terminal_id)
        elif edge.kind == "terminal_connectivity_node":
            if source.kind == "terminal" and target.kind == "connectivity_node":
                terminal_id, connectivity_id = source.node_id, target.node_id
            elif target.kind == "terminal" and source.kind == "connectivity_node":
                terminal_id, connectivity_id = target.node_id, source.node_id
            else:
                continue
            terminal_connectivities.setdefault(terminal_id, set()).add(
                connectivity_id
            )

    owners_by_connectivity: dict[str, set[str]] = {}
    for terminal_id, owner_id in terminal_owner.items():
        for connectivity_id in terminal_connectivities.get(terminal_id, ()):
            owners_by_connectivity.setdefault(connectivity_id, set()).add(owner_id)

    records: list[Mapping[str, object]] = []
    for node in spec.nodes:
        if (
            node.kind != "equipment"
            or _type_code(node) not in TWO_TERMINAL_SERIAL_TYPE_CODES
        ):
            continue
        terminal_ids = tuple(sorted(owner_terminals.get(node.node_id, ())))
        if len(terminal_ids) != 2:
            continue
        free_terminals: list[Mapping[str, object]] = []
        for terminal_id in terminal_ids:
            connectivity_ids = tuple(
                sorted(terminal_connectivities.get(terminal_id, ()))
            )
            if len(connectivity_ids) != 1:
                reason_code = "TERMINAL_CONNECTIVITY_COUNT_NOT_ONE"
            elif owners_by_connectivity.get(connectivity_ids[0], set()) == {
                node.node_id
            }:
                reason_code = "EXCLUSIVE_LEAF_CONNECTIVITY_NODE"
            else:
                continue
            terminal = nodes_by_id[terminal_id]
            free_terminals.append(
                {
                    "terminal_node_id": terminal_id,
                    "terminal_raw_id": terminal.raw_id,
                    "connectivity_node_ids": connectivity_ids,
                    "connectivity_node_raw_ids": tuple(
                        nodes_by_id[item].raw_id
                        for item in connectivity_ids
                        if item in nodes_by_id
                    ),
                    "reason_code": reason_code,
                }
            )
        if free_terminals:
            records.append(
                {
                    "device_node_id": node.node_id,
                    "device_raw_id": node.raw_id,
                    "equipment_type_code": _type_code(node),
                    "free_terminal_count": len(free_terminals),
                    "free_terminals": tuple(free_terminals),
                }
            )
    return tuple(records)


def _classify_node(
    node: DiagramNode,
    *,
    spec: DiagramSpec,
    in_room_by_node: Mapping[str, str],
    nodes_by_id: Mapping[str, DiagramNode],
    semantic_neighbor_ids: tuple[str, ...],
    source_degree: int,
    evidence: DrawingEligibilityEvidence | None,
    model_terminal_count: int | None,
) -> DrawingEligibilityDecision:
    type_code = _type_code(node)
    if (
        node.kind == "equipment"
        and type_code == "1702"
        and node.attributes.get("line_segment_projection_status") == "incomplete"
    ):
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.PROJECTION_INCOMPLETE,
            reason_code=str(
                node.attributes.get("line_segment_projection_reason")
                or "LINE_SEGMENT_PROJECTION_INCOMPLETE"
            ),
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
            allow_evidence_disposition_override=False,
        )
    if (
        node.kind == "equipment"
        and type_code in TWO_TERMINAL_SERIAL_TYPE_CODES
        and model_terminal_count is not None
        and model_terminal_count != 2
    ):
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.PROJECTION_INCOMPLETE,
            reason_code="SERIAL_EQUIPMENT_TERMINAL_COUNT_NOT_TWO",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
            model_terminal_count=model_terminal_count,
            allow_evidence_disposition_override=False,
        )
    if node.kind == "equipment" and type_code in ELECTRICAL_SVG_EXCLUDED_TYPE_CODES:
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.CONFIRMED_EXTERNAL,
            disposition_override=DrawingDisposition.EXCLUDE,
            reason_code="ELECTRICAL_SVG_EXCLUDED_TYPE",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )
    if (
        node.kind == "equipment"
        and type_code in SOURCE_ISOLATED_NON_NORMATIVE_TYPE_CODES
        and source_degree == 0
    ):
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
            disposition_override=DrawingDisposition.EXCLUDE,
            reason_code="SOURCE_ISOLATED_NON_NORMATIVE_EQUIPMENT_TYPE",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )

    room_id = in_room_by_node.get(node.node_id) or _usable_room_id(node)
    if room_id is not None:
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.IN_ROOM,
            reason_code="CURRENT_ROOM_ASSIGNMENT",
            evidence=evidence,
            candidate_rooms=(room_id,),
        )
    if node.kind != "equipment":
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.STRUCTURAL_DERIVED,
            reason_code="STRUCTURAL_NODE_FOLLOWS_RETAINED_TOPOLOGY",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )

    explicit = _explicit_evidence_result(evidence, spec)
    if type_code in ROOM_REQUIRED_TYPE_CODES:
        if explicit and explicit[0] is OutdoorEquipmentClassification.CONFIRMED_EXTERNAL:
            return _decision(
                node,
                classification=OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE,
                reason_code="CONFLICTING_HARD_TYPE_EXTERNAL_EVIDENCE",
                evidence=evidence,
                semantic_neighbors=semantic_neighbor_ids,
            )
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.ROOM_REQUIRED_BUT_UNASSIGNED,
            reason_code="ROOM_REQUIRED_EQUIPMENT_TYPE",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )
    if type_code in CLEAR_EXTERNAL_TYPE_CODES:
        return _decision(
            node,
            classification=OutdoorEquipmentClassification.CONFIRMED_EXTERNAL,
            reason_code="CLEAR_FEEDER_SIDE_EQUIPMENT_TYPE",
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )
    if explicit is not None:
        return _decision(
            node,
            classification=explicit[0],
            reason_code=explicit[1],
            evidence=evidence,
            semantic_neighbors=semantic_neighbor_ids,
        )

    candidate_rooms = set(_node_room_candidates(node))
    station_internal_flag = bool(
        node.attributes.get("station_internal_topology")
        or node.attributes.get("room_required")
        or candidate_rooms
    )
    external_flag = bool(
        node.attributes.get("station_external_topology")
        or node.attributes.get("outdoor_installation_confirmed")
    )
    room_neighbor_ids: list[str] = []
    external_neighbor_ids: list[str] = []
    typed_neighbor_ids: list[str] = []
    hard_station_neighbor = False
    for neighbor_id in semantic_neighbor_ids:
        neighbor = nodes_by_id[neighbor_id]
        neighbor_type = _type_code(neighbor)
        if neighbor_type:
            typed_neighbor_ids.append(neighbor_id)
        neighbor_room = in_room_by_node.get(neighbor_id) or _usable_room_id(neighbor)
        if neighbor_room and neighbor_type:
            room_neighbor_ids.append(neighbor_id)
            candidate_rooms.add(neighbor_room)
            hard_station_neighbor = hard_station_neighbor or (
                neighbor_type in ROOM_REQUIRED_TYPE_CODES
            )
        if neighbor_type in CLEAR_EXTERNAL_TYPE_CODES and not neighbor_room:
            external_neighbor_ids.append(neighbor_id)

    same_room_consensus = bool(
        len(room_neighbor_ids) >= 2 and len(candidate_rooms) == 1
    )
    station_internal = station_internal_flag or hard_station_neighbor or same_room_consensus
    feeder_external_support = bool(
        len(external_neighbor_ids) >= 2
        and set(typed_neighbor_ids) == set(external_neighbor_ids)
        and not room_neighbor_ids
    )

    if station_internal and (external_flag or feeder_external_support):
        classification = OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE
        reason_code = "CONFLICTING_STATION_AND_FEEDER_TOPOLOGY"
    elif station_internal:
        classification = (
            OutdoorEquipmentClassification.ROOM_REQUIRED_BUT_UNASSIGNED
        )
        reason_code = "STATION_INTERNAL_NEIGHBOR_CONSENSUS"
    elif external_flag:
        classification = OutdoorEquipmentClassification.CONFIRMED_EXTERNAL
        reason_code = "CONFIRMED_FEEDER_EXTERNAL_TOPOLOGY"
    elif feeder_external_support:
        classification = OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE
        reason_code = "FEEDER_SIDE_TOPOLOGY_SUPPORT_ONLY"
    else:
        classification = OutdoorEquipmentClassification.INSUFFICIENT_EVIDENCE
        reason_code = (
            "LOCATION_VARIABLE_DEVICE_REQUIRES_MORE_EVIDENCE"
            if type_code in LOCATION_VARIABLE_TYPE_CODES
            else "UNCLASSIFIED_ROOMLESS_EQUIPMENT_TYPE"
        )
    return _decision(
        node,
        classification=classification,
        reason_code=reason_code,
        evidence=evidence,
        semantic_neighbors=semantic_neighbor_ids,
        candidate_rooms=tuple(sorted(candidate_rooms)),
    )


def _lineage_values(edge: DiagramEdge) -> set[str]:
    values: set[str] = set(edge.evidence_edge_ids) | set(edge.source_row_ids)
    for key in (
        "source_line_segment_key",
        "source_line_segment_raw_id",
        "source_line_segment_source_row_ids",
        "connectivity_node_keys",
        "connectivity_node_raw_ids",
        "evidence_edge_ids",
        "source_node_ids",
        "source_edge_ids",
    ):
        values.update(_tuple_of_strings(edge.attributes.get(key)))
    return values


def _rebuild_room_projection(
    display_graph: DisplayGraph,
    *,
    source_resolution: RoomMembershipResolution,
) -> DisplayGraph:
    base = replace(display_graph, room_groups=())
    room_groups = build_room_groups(base, resolution=source_resolution)
    room_internal_edge_ids = {
        edge.edge_id for group in room_groups for edge in group.internal_edges
    }
    room_boundary_edge_ids = {
        port.display_edge_id for group in room_groups for port in group.boundary_ports
    }
    classified_edges = tuple(
        replace(
            edge,
            attributes={
                **edge.attributes,
                "relation_role": (
                    "room_internal"
                    if edge.edge_id in room_internal_edge_ids
                    else (
                        "room_boundary"
                        if edge.edge_id in room_boundary_edge_ids
                        else edge.attributes.get("relation_role", "unassigned")
                    )
                ),
                "route_scope": (
                    "feeder_global"
                    if edge.attributes.get("display_edge_role")
                    == "feeder_line_segment"
                    else (
                        "cross_link"
                        if edge.edge_id in room_boundary_edge_ids
                        or edge.attributes.get("relation_role") == "cross_link"
                        else "room_local"
                    )
                ),
            },
        )
        for edge in base.edges
    )
    classified = replace(base, edges=classified_edges, room_groups=())
    room_groups = build_room_groups(classified, resolution=source_resolution)
    bus_groups = tuple(
        bus_group for room_group in room_groups for bus_group in room_group.bus_groups
    )
    bay_groups = tuple(
        bay_group for room_group in room_groups for bay_group in room_group.bay_groups
    )
    retained_node_ids = {node.node_id for node in classified.nodes}
    return replace(
        classified,
        room_groups=room_groups,
        metadata={
            **classified.metadata,
            "display_node_count": len(classified.nodes),
            "display_edge_count": len(classified.edges),
            "room_group_count": len(room_groups),
            "room_group_member_count": sum(len(group.members) for group in room_groups),
            "room_internal_edge_count": sum(
                len(group.internal_edges) for group in room_groups
            ),
            "room_boundary_port_count": sum(
                len(group.boundary_ports) for group in room_groups
            ),
            "room_group_ids": tuple(group.room_id for group in room_groups),
            "room_membership_unassigned_count": sum(
                evidence.room_id is None
                for node_id, evidence in source_resolution.evidence_by_node.items()
                if node_id in retained_node_ids
            ),
            "bus_group_count": len(bus_groups),
            "physical_busbar_count": sum(
                len(group.busbar_nodes) for group in bus_groups
            ),
            "bay_group_count": len(bay_groups),
            "bay_role_counts": dict(
                sorted(Counter(group.role for group in bay_groups).items())
            ),
        },
    )


def project_drawing_eligibility(
    spec: DiagramSpec,
    source_display_graph: DisplayGraph,
    *,
    evidence_by_node: Mapping[
        str, DrawingEligibilityEvidence | Mapping[str, object]
    ]
    | None = None,
) -> DrawingProjectionBundle:
    """Classify roomless equipment and build the drawable graph projection."""

    if source_display_graph.source_diagram_id != spec.diagram_id:
        raise ValueError("drawing eligibility inputs refer to different diagrams")

    evidence_map = _coerce_evidence_map(evidence_by_node)
    model_terminal_counts = _model_terminal_counts(spec)
    serial_terminal_boundary_records = _serial_terminal_boundary_records(spec)
    nodes_by_id = {node.node_id: node for node in source_display_graph.nodes}
    adjacency = {node_id: set() for node_id in nodes_by_id}
    for edge in source_display_graph.edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)

    in_room_by_node = {
        member.node_id: group.room_id
        for group in source_display_graph.room_groups
        for member in group.members
    }
    source_room_resolution = resolve_room_memberships(
        source_display_graph.nodes,
        source_display_graph.edges,
    )
    initial_decisions = tuple(
        _classify_node(
            node,
            spec=spec,
            in_room_by_node=in_room_by_node,
            nodes_by_id=nodes_by_id,
            semantic_neighbor_ids=_semantic_neighbors(
                node.node_id,
                adjacency=adjacency,
                nodes_by_id=nodes_by_id,
            ),
            source_degree=len(adjacency[node.node_id]),
            evidence=evidence_map.get(node.node_id),
            model_terminal_count=model_terminal_counts.get(node.node_id),
        )
        for node in source_display_graph.nodes
    )
    initial_decisions_by_node = {
        item.node_id: item for item in initial_decisions
    }
    deferred_line_node_ids = {
        item.node_id
        for item in initial_decisions
        if item.disposition is DrawingDisposition.DEFER
        and item.equipment_type_code == "1702"
        and item.reason_code.startswith("LINE_SEGMENT_")
    }
    initially_unavailable_node_ids = {
        item.node_id
        for item in initial_decisions
        if item.disposition in {DrawingDisposition.DEFER, DrawingDisposition.EXCLUDE}
    }
    decisions_by_node = dict(initial_decisions_by_node)
    # Composite membership is a container relation, never an electrical edge.
    # A terminal-less parent is represented by its children only when the
    # complete declared member set is present and retained in this projection.
    for node in source_display_graph.nodes:
        members = _tuple_of_strings(node.attributes.get("composite_member_ids"))
        if (
            _type_code(node) != "1720"
            or model_terminal_counts.get(node.node_id) != 0
            or adjacency[node.node_id]
            or not members
        ):
            continue
        if not all(
            member_id != node.node_id
            and member_id in nodes_by_id
            and nodes_by_id[member_id].attributes.get("composite_switch_id") == node.node_id
            and model_terminal_counts.get(member_id, 0) > 0
            and initial_decisions_by_node[member_id].disposition
            in {DrawingDisposition.DRAW, DrawingDisposition.DRAW_REVIEW}
            for member_id in members
        ):
            continue
        decisions_by_node[node.node_id] = _decision(
            node,
            classification=OutdoorEquipmentClassification.STRUCTURAL_DERIVED,
            disposition_override=DrawingDisposition.EXCLUDE,
            reason_code="COMPOSITE_PARENT_REPRESENTED_BY_MEMBERS",
            semantic_neighbors=tuple(sorted(members)),
            evidence=evidence_map.get(node.node_id),
            model_terminal_count=0,
            allow_evidence_disposition_override=False,
        )
    for node in source_display_graph.nodes:
        if (
            node.kind != "connectivity_node"
            or node.node_id in source_display_graph.roots
            or len(adjacency[node.node_id]) != 2
            or not (adjacency[node.node_id] & deferred_line_node_ids)
        ):
            continue
        retained_neighbors = (
            adjacency[node.node_id] - initially_unavailable_node_ids
        )
        if len(retained_neighbors) != 1:
            continue
        decisions_by_node[node.node_id] = _decision(
            node,
            classification=OutdoorEquipmentClassification.PROJECTION_INCOMPLETE,
            reason_code="ADJACENT_DEFERRED_LINE_SEGMENT_BOUNDARY",
            evidence=evidence_map.get(node.node_id),
            semantic_neighbors=_semantic_neighbors(
                node.node_id,
                adjacency=adjacency,
                nodes_by_id=nodes_by_id,
            ),
            allow_evidence_disposition_override=False,
        )
    for record in serial_terminal_boundary_records:
        device_node_id = str(record["device_node_id"])
        device_decision = decisions_by_node.get(device_node_id)
        if (
            device_decision is not None
            and int(record["free_terminal_count"]) == 2
            and device_decision.classification
            is not OutdoorEquipmentClassification.IN_ROOM
            and device_decision.disposition
            in {DrawingDisposition.DRAW, DrawingDisposition.DRAW_REVIEW}
        ):
            device_node = nodes_by_id[device_node_id]
            decisions_by_node[device_node_id] = _decision(
                device_node,
                classification=OutdoorEquipmentClassification.PROJECTION_INCOMPLETE,
                reason_code="ISOLATED_TWO_TERMINAL_SERIAL_EQUIPMENT",
                evidence=evidence_map.get(device_node_id),
                semantic_neighbors=_semantic_neighbors(
                    device_node_id,
                    adjacency=adjacency,
                    nodes_by_id=nodes_by_id,
                ),
                model_terminal_count=model_terminal_counts.get(device_node_id),
                allow_evidence_disposition_override=False,
            )
    decisions = tuple(
        decisions_by_node[node.node_id]
        for node in source_display_graph.nodes
    )
    deferred_node_ids = {
        item.node_id
        for item in decisions
        if item.disposition is DrawingDisposition.DEFER
    }
    excluded_node_ids = {
        item.node_id
        for item in decisions
        if item.disposition is DrawingDisposition.EXCLUDE
    }
    deferred_aliases = set(deferred_node_ids)
    for node_id in deferred_node_ids:
        node = nodes_by_id[node_id]
        deferred_aliases.add(node.raw_id)
        deferred_aliases.update(node.source_row_ids)
    excluded_aliases = set(excluded_node_ids)
    for node_id in excluded_node_ids:
        node = nodes_by_id[node_id]
        excluded_aliases.add(node.raw_id)
        excluded_aliases.update(node.source_row_ids)

    retained_edges: list[DiagramEdge] = []
    deferred_edges: list[DeferredDisplayEdge] = []
    for edge in source_display_graph.edges:
        incident = tuple(
            node_id
            for node_id in (edge.source, edge.target)
            if node_id in deferred_node_ids
        )
        incident_excluded = tuple(
            node_id
            for node_id in (edge.source, edge.target)
            if node_id in excluded_node_ids
        )
        lineage_values = _lineage_values(edge)
        lineage = tuple(sorted(lineage_values & deferred_aliases))
        lineage_excluded = tuple(sorted(lineage_values & excluded_aliases))
        if incident or lineage or incident_excluded or lineage_excluded:
            deferred_edges.append(
                DeferredDisplayEdge(
                    edge_id=edge.edge_id,
                    reason_code=(
                        "INCIDENT_TO_EXCLUDED_NODE"
                        if incident_excluded
                        else (
                            "INCIDENT_TO_DEFERRED_NODE"
                            if incident
                            else (
                                "PROVENANCE_CONTAINS_EXCLUDED_OBJECT"
                                if lineage_excluded
                                else "PROVENANCE_CONTAINS_DEFERRED_OBJECT"
                            )
                        )
                    ),
                    incident_deferred_node_ids=incident,
                    lineage_deferred_object_ids=lineage,
                    incident_excluded_node_ids=incident_excluded,
                    lineage_excluded_object_ids=lineage_excluded,
                )
            )
        else:
            retained_edges.append(edge)

    serial_boundaries_by_device = {
        str(record["device_node_id"]): record
        for record in serial_terminal_boundary_records
    }
    serial_boundary_by_connectivity: dict[str, Mapping[str, object]] = {}
    for record in serial_terminal_boundary_records:
        if str(record["device_node_id"]) in deferred_node_ids:
            continue
        for terminal_record in record["free_terminals"]:
            if terminal_record["reason_code"] != "EXCLUSIVE_LEAF_CONNECTIVITY_NODE":
                continue
            for connectivity_node_id in terminal_record["connectivity_node_ids"]:
                serial_boundary_by_connectivity[str(connectivity_node_id)] = {
                    "device_node_id": record["device_node_id"],
                    "device_raw_id": record["device_raw_id"],
                    "terminal_node_id": terminal_record["terminal_node_id"],
                    "terminal_raw_id": terminal_record["terminal_raw_id"],
                }

    def _retained_projection_node(node: DiagramNode) -> DiagramNode:
        record = serial_boundaries_by_device.get(node.node_id)
        if record is not None:
            free_terminal_count = int(record["free_terminal_count"])
            return replace(
                node,
                attributes={
                    **node.attributes,
                    "connection_integrity_status": (
                        "isolated_with_two_free_terminals"
                        if free_terminal_count == 2
                        else "partial_with_free_terminal"
                    ),
                    "serial_free_terminal_count": record["free_terminal_count"],
                    "serial_free_terminal_boundaries": record["free_terminals"],
                },
            )
        boundary = serial_boundary_by_connectivity.get(node.node_id)
        if boundary is not None:
            return replace(
                node,
                attributes={
                    **node.attributes,
                    "connection_integrity_status": "serial_free_terminal_boundary",
                    "boundary_device_node_id": boundary["device_node_id"],
                    "boundary_device_raw_id": boundary["device_raw_id"],
                    "boundary_terminal_node_id": boundary["terminal_node_id"],
                    "boundary_terminal_raw_id": boundary["terminal_raw_id"],
                },
            )
        return node

    retained_nodes = tuple(
        _retained_projection_node(node)
        for node in source_display_graph.nodes
        if node.node_id not in excluded_node_ids
        and node.node_id not in deferred_node_ids
    )
    retained_node_ids = {node.node_id for node in retained_nodes}
    retained_edges_tuple = tuple(
        edge
        for edge in retained_edges
        if edge.source in retained_node_ids and edge.target in retained_node_ids
    )
    used_node_ids = {
        node_id
        for edge in retained_edges_tuple
        for node_id in (edge.source, edge.target)
    }
    retained_nodes = tuple(
        node
        for node in retained_nodes
        if node.kind not in {"connectivity_node", "terminal"}
        or node.node_id in used_node_ids
        or node.node_id in source_display_graph.roots
    )
    retained_node_ids = {node.node_id for node in retained_nodes}
    retained_edges_tuple = tuple(
        edge
        for edge in retained_edges_tuple
        if edge.source in retained_node_ids and edge.target in retained_node_ids
    )
    source_edge_ids = {edge.edge_id for edge in source_display_graph.edges}
    drawable_edge_ids = {edge.edge_id for edge in retained_edges_tuple}
    fabricated_bypass_detected = not drawable_edge_ids <= source_edge_ids

    drawable = _rebuild_room_projection(
        replace(
            source_display_graph,
            nodes=retained_nodes,
            edges=retained_edges_tuple,
            roots=tuple(
                root for root in source_display_graph.roots if root in retained_node_ids
            ),
            room_groups=(),
            metadata={
                **source_display_graph.metadata,
                "drawing_eligibility_schema_version": (
                    DRAWING_ELIGIBILITY_SCHEMA_VERSION
                ),
                "drawing_eligibility_applied": True,
                "drawing_eligibility_source_display_node_count": len(
                    source_display_graph.nodes
                ),
                "drawing_eligibility_source_display_edge_count": len(
                    source_display_graph.edges
                ),
            },
        ),
        source_resolution=source_room_resolution,
    )
    classification_counts = dict(
        sorted(Counter(item.classification.value for item in decisions).items())
    )
    review_ids = tuple(
        item.node_id
        for item in decisions
        if item.disposition is DrawingDisposition.DRAW_REVIEW
    )
    retained_deferred_equipment_ids = tuple(
        node.node_id
        for node in drawable.nodes
        if node.kind == "equipment" and node.node_id in deferred_node_ids
    )
    exclusion_reason_counts = dict(
        sorted(
            Counter(
                item.reason_code
                for item in decisions
                if item.disposition is DrawingDisposition.EXCLUDE
            ).items()
        )
    )
    excluded_edge_count = sum(
        bool(
            item.incident_excluded_node_ids
            or item.lineage_excluded_object_ids
        )
        for item in deferred_edges
    )
    deferred_edge_count = sum(
        bool(
            item.incident_deferred_node_ids
            or item.lineage_deferred_object_ids
        )
        for item in deferred_edges
    )
    projection_status = (
        "complete_with_deferred_anomalies_and_excluded_assets"
        if deferred_node_ids and excluded_node_ids
        else (
            "complete_with_deferred_anomalies"
            if deferred_node_ids
            else (
                "complete_with_excluded_assets"
                if excluded_node_ids
                else (
                    "complete_with_review_items" if review_ids else "complete"
                )
            )
        )
    )
    serial_terminal_count_issue_count = sum(
        item.reason_code == "SERIAL_EQUIPMENT_TERMINAL_COUNT_NOT_TWO"
        for item in decisions
    )
    incomplete_line_segment_count = sum(
        item.node_kind == "equipment"
        and item.equipment_type_code == "1702"
        and item.reason_code.startswith("LINE_SEGMENT_")
        for item in decisions
    )
    derived_deferred_boundary_node_count = sum(
        item.reason_code == "ADJACENT_DEFERRED_LINE_SEGMENT_BOUNDARY"
        for item in decisions
    )
    confirmed_connection_issue_count = (
        serial_terminal_count_issue_count
        + incomplete_line_segment_count
        + len(serial_terminal_boundary_records)
    )
    connection_integrity_audit = {
        "schema_version": 1,
        "scope": "model_connection_integrity_before_layout",
        "status": (
            "complete_with_connection_anomalies"
            if confirmed_connection_issue_count
            else "passed"
        ),
        "confirmed_issue_count": confirmed_connection_issue_count,
        "serial_terminal_count_issue_count": (
            serial_terminal_count_issue_count
        ),
        "incomplete_line_segment_count": incomplete_line_segment_count,
        "serial_free_terminal_device_count": len(
            serial_terminal_boundary_records
        ),
        "serial_free_terminal_count": sum(
            int(record["free_terminal_count"])
            for record in serial_terminal_boundary_records
        ),
        "derived_deferred_boundary_node_count": (
            derived_deferred_boundary_node_count
        ),
        "port_binding_audit_is_separate": True,
        "fabricated_bypass_detected": fabricated_bypass_detected,
    }
    metadata = {
        "schema_version": DRAWING_ELIGIBILITY_SCHEMA_VERSION,
        "projection_status": projection_status,
        "completeness_basis": "drawable_display_graph",
        "source_display_node_count": len(source_display_graph.nodes),
        "drawable_node_count": len(drawable.nodes),
        "deferred_node_count": len(deferred_node_ids),
        "excluded_node_count": len(excluded_node_ids),
        "exclusion_reason_counts": exclusion_reason_counts,
        "retained_deferred_equipment_count": len(
            retained_deferred_equipment_ids
        ),
        "deferred_equipment_render_policy": (
            "omit_from_electrical_svg_preserve_source_spec_and_deferred_ledger"
        ),
        "excluded_equipment_render_policy": (
            "omit_from_electrical_svg_preserve_source_spec"
        ),
        "source_display_edge_count": len(source_display_graph.edges),
        "drawable_edge_count": len(drawable.edges),
        "deferred_edge_count": deferred_edge_count,
        "excluded_edge_count": excluded_edge_count,
        "withheld_edge_count": len(deferred_edges),
        "retained_review_node_count": len(review_ids),
        "classification_counts": classification_counts,
        "deferred_ledger_complete": all(
            item.reason_code for item in deferred_edges
        ),
        "fabricated_bypass_detected": fabricated_bypass_detected,
        "problem_evidence_preserved": True,
        "serial_free_terminal_device_count": len(
            serial_terminal_boundary_records
        ),
        "serial_free_terminal_count": sum(
            int(record["free_terminal_count"])
            for record in serial_terminal_boundary_records
        ),
        "isolated_two_terminal_serial_device_count": sum(
            int(record["free_terminal_count"]) == 2
            for record in serial_terminal_boundary_records
        ),
        "serial_terminal_boundary_records": serial_terminal_boundary_records,
        "connection_integrity_audit": connection_integrity_audit,
    }
    return DrawingProjectionBundle(
        source_display_graph=source_display_graph,
        drawable_display_graph=drawable,
        node_decisions=decisions,
        deferred_edges=tuple(deferred_edges),
        retained_review_node_ids=review_ids,
        metadata=metadata,
    )


__all__ = [
    "CLEAR_EXTERNAL_TYPE_CODES",
    "DRAWING_ELIGIBILITY_SCHEMA_VERSION",
    "ELECTRICAL_SVG_EXCLUDED_TYPE_CODES",
    "DrawingDisposition",
    "DrawingEligibilityDecision",
    "DrawingEligibilityEvidence",
    "DrawingProjectionBundle",
    "LOCATION_VARIABLE_TYPE_CODES",
    "OutdoorEquipmentClassification",
    "ROOM_REQUIRED_TYPE_CODES",
    "SOURCE_ISOLATED_NON_NORMATIVE_TYPE_CODES",
    "TWO_TERMINAL_SERIAL_TYPE_CODES",
    "project_drawing_eligibility",
]
