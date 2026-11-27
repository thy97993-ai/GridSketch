"""Deterministically adjudicate finite roomless physical components.

The adjudicator works on the complete physical ``DisplayGraph``.  Roomless
equipment and physical structural nodes form finite connected components;
only explicit room, external-boundary, or upstream facts may anchor a
component.  Unknown nodes carry connectivity but never become evidence for
another unknown node, so repeated traversal cannot create a self-supporting
classification.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping

from .diagrams import DiagramNode, DiagramSpec, DisplayGraph


ROOMLESS_COMPONENT_SCHEMA_VERSION = "roomless-component-adjudication-v2"

CONFIRMED_EXTERNAL = "CONFIRMED_EXTERNAL"
ROOM_REQUIRED_BUT_UNASSIGNED = "ROOM_REQUIRED_BUT_UNASSIGNED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

DRAW = "draw"
DEFER = "defer"
DRAW_REVIEW = "draw_review"

BOUNDARY_CONTEXT = "BOUNDARY_CONTEXT"
UNPLACEABLE_COMPONENT = "UNPLACEABLE_COMPONENT"

_COMPONENT_SOURCE = "roomless_component_adjudication"
_PHYSICAL_NODE_KINDS = frozenset(
    {"equipment", "line_end", "terminal", "connectivity_node"}
)
_CLEAR_EXTERNAL_TYPE_CODES = frozenset({"1702", "1714", "1719"})
_ROOM_ATTRIBUTE_KEYS = (
    "visual_room_id",
    "room_id",
    "container_room_id",
    "parent_room_id",
    "composite_room_id",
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
_UPSTREAM_FIELDS = (
    "node_id",
    "problem_existence",
    "candidate_status",
    "status",
    "selected_room_id",
    "selected_values",
    "missing_fields",
    "blocking_reasons",
    "evidence_codes",
    "source",
    "dataset_fingerprint",
    "context_version",
    "adjudicated_classification",
    "drawing_disposition",
    "adjudication_reason_code",
    "reason_code",
    "component_id",
)
_VALID_CLASSIFICATIONS = frozenset(
    {
        CONFIRMED_EXTERNAL,
        ROOM_REQUIRED_BUT_UNASSIGNED,
        INSUFFICIENT_EVIDENCE,
    }
)
_VALID_DISPOSITIONS = frozenset({DRAW, DEFER, DRAW_REVIEW})


def _stable_strings(value: object) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable):
        return tuple(
            sorted({str(item) for item in value if item not in (None, "")})
        )
    return (str(value),)


def _text(value: object) -> str:
    return str(value).strip() if value not in (None, "") else ""


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {
            "1",
            "true",
            "yes",
            "confirmed",
            "external",
        }
    return bool(value)


def _upstream_payload(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return dict(value)
    result: dict[str, object] = {}
    for key in _UPSTREAM_FIELDS:
        if hasattr(value, key):
            result[key] = getattr(value, key)
    return result


def _selected_room_id(values: Mapping[str, object]) -> str:
    selected = values.get("selected_room_id")
    selected_values = values.get("selected_values")
    if isinstance(selected_values, Mapping):
        selected = selected_values.get("DSUBSTATION_ID", selected)
    return _text(selected)


def _default_disposition(classification: str) -> str:
    return {
        CONFIRMED_EXTERNAL: DRAW,
        ROOM_REQUIRED_BUT_UNASSIGNED: DEFER,
        INSUFFICIENT_EVIDENCE: DRAW_REVIEW,
    }[classification]


@dataclass(frozen=True)
class _UpstreamFacts:
    original_value: object | None = None
    preserve_exact: bool = False
    payload: Mapping[str, object] = field(default_factory=dict)
    source: str = ""
    evidence_codes: tuple[str, ...] = ()
    room_ids: tuple[str, ...] = ()
    external_anchor: bool = False
    unplaceable_anchor: bool = False
    direct_classification: str = ""
    direct_disposition: str = ""
    direct_reason_code: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "evidence_codes", _stable_strings(self.evidence_codes))
        object.__setattr__(self, "room_ids", _stable_strings(self.room_ids))


def _coerce_upstream_fact(
    value: object,
    *,
    spec: DiagramSpec,
) -> _UpstreamFacts:
    payload = _upstream_payload(value)
    source = _text(payload.get("source")) or "upstream_evidence"
    codes = _stable_strings(payload.get("evidence_codes"))
    code_set = set(codes)
    selected_room = _selected_room_id(payload)

    stale = bool(
        (
            payload.get("dataset_fingerprint") not in (None, "")
            and _text(payload.get("dataset_fingerprint"))
            != spec.dataset_fingerprint
        )
        or (
            payload.get("context_version") not in (None, "")
            and _text(payload.get("context_version")) != spec.context_version
        )
    )
    self_generated = source == _COMPONENT_SOURCE
    if stale:
        return _UpstreamFacts(
            original_value=value,
            payload=payload,
            source=source,
            evidence_codes=codes,
            direct_classification=INSUFFICIENT_EVIDENCE,
            direct_disposition=DRAW_REVIEW,
            direct_reason_code="STALE_UPSTREAM_EVIDENCE",
        )
    if self_generated:
        # A prior result may be supplied for lineage, but it is deliberately
        # not an anchor for the next run of the same adjudicator.
        return _UpstreamFacts(payload=payload, source=source, evidence_codes=codes)

    explicit = _text(payload.get("adjudicated_classification")).upper()
    disposition = _text(payload.get("drawing_disposition")).casefold()
    reason_code = _text(
        payload.get("adjudication_reason_code") or payload.get("reason_code")
    )
    if explicit:
        if explicit not in _VALID_CLASSIFICATIONS or (
            disposition and disposition not in _VALID_DISPOSITIONS
        ):
            return _UpstreamFacts(
                original_value=value,
                payload=payload,
                source=source,
                evidence_codes=codes,
                direct_classification=INSUFFICIENT_EVIDENCE,
                direct_disposition=DRAW_REVIEW,
                direct_reason_code="INVALID_UPSTREAM_COMPONENT_EVIDENCE",
            )
        return _UpstreamFacts(
            original_value=value,
            preserve_exact=True,
            payload=payload,
            source=source,
            evidence_codes=codes,
            room_ids=(selected_room,) if selected_room else (),
            external_anchor=explicit == CONFIRMED_EXTERNAL,
            unplaceable_anchor=explicit == ROOM_REQUIRED_BUT_UNASSIGNED,
            direct_classification=explicit,
            direct_disposition=disposition or _default_disposition(explicit),
            direct_reason_code=reason_code or "EXPLICIT_UPSTREAM_ADJUDICATION",
        )

    missing = set(_stable_strings(payload.get("missing_fields")))
    blocking = set(_stable_strings(payload.get("blocking_reasons")))
    problem = _text(payload.get("problem_existence")).casefold()
    status = _text(payload.get("candidate_status") or payload.get("status")).casefold()
    external_closed = bool(code_set & _EXTERNAL_NULL_CODES) and not blocking and (
        "DSUBSTATION_ID" not in missing
    ) and status in {"selected_best", "equivalent_best_canonicalized", "applied"}
    required_open = bool(
        problem == "confirmed"
        and (
            "DSUBSTATION_ID" in missing
            or bool(code_set & _ROOM_REQUIRED_CODES)
            or bool(blocking & _ROOM_REQUIRED_CODES)
        )
    )
    if external_closed and required_open:
        return _UpstreamFacts(
            payload=payload,
            source=source,
            evidence_codes=codes,
            direct_classification=INSUFFICIENT_EVIDENCE,
            direct_disposition=DRAW_REVIEW,
            direct_reason_code="CONFLICTING_UPSTREAM_ROOM_EVIDENCE",
        )
    if external_closed:
        return _UpstreamFacts(
            payload=payload,
            source=source,
            evidence_codes=codes,
            external_anchor=True,
            direct_classification=CONFIRMED_EXTERNAL,
            direct_disposition=DRAW,
            direct_reason_code="UPSTREAM_NULL_ROOM_RESOLVED",
        )
    if selected_room:
        return _UpstreamFacts(
            payload=payload,
            source=source,
            evidence_codes=codes,
            room_ids=(selected_room,),
            unplaceable_anchor=True,
            direct_classification=ROOM_REQUIRED_BUT_UNASSIGNED,
            direct_disposition=DEFER,
            direct_reason_code="UPSTREAM_ROOM_SELECTED_NOT_APPLIED",
        )
    if required_open:
        return _UpstreamFacts(
            payload=payload,
            source=source,
            evidence_codes=codes,
            unplaceable_anchor=True,
            direct_classification=ROOM_REQUIRED_BUT_UNASSIGNED,
            direct_disposition=DEFER,
            direct_reason_code="UPSTREAM_ROOM_REQUIREMENT_CONFIRMED",
        )
    if problem in {"insufficient", "blocked"} or blocking or missing:
        return _UpstreamFacts(
            payload=payload,
            source=source,
            evidence_codes=codes,
            direct_classification=INSUFFICIENT_EVIDENCE,
            direct_disposition=DRAW_REVIEW,
            direct_reason_code="UPSTREAM_ROOM_EVIDENCE_NOT_CLOSED",
        )
    return _UpstreamFacts(
        payload=payload,
        source=source,
        evidence_codes=codes,
        external_anchor=BOUNDARY_CONTEXT in code_set,
        unplaceable_anchor=UNPLACEABLE_COMPONENT in code_set,
    )


def _is_boundary_context(node: DiagramNode) -> bool:
    return bool(
        node.attributes.get("display_role") == "external_feeder_boundary"
        or node.attributes.get("view_role") == "boundary_stub"
    )


def _has_external_attribute(node: DiagramNode) -> bool:
    return bool(
        _is_boundary_context(node)
        or _truthy(node.attributes.get("station_external_topology"))
        or _truthy(node.attributes.get("outdoor_installation_confirmed"))
        or _truthy(node.attributes.get("boundary_context"))
    )


def _is_clear_external_type(node: DiagramNode) -> bool:
    type_code = _text(
        node.attributes.get("equipment_type_code") or node.symbol_key
    )
    return node.kind == "equipment" and type_code in _CLEAR_EXTERNAL_TYPE_CODES


def _edge_carries_physical_topology(edge: object) -> bool:
    return bool(
        edge.physical
        or (
            edge.attributes.get("topology_semantics")
            in {
                "display_projection_of_physical_incidence",
                "display_projection_of_physical_ac_line_segment",
            }
            and edge.evidence_edge_ids
        )
    )


def _source_line_segment_node_ids(edge: object) -> tuple[str, ...]:
    """Return the explicit source PSR represented by a projected line edge."""

    return _stable_strings(edge.attributes.get("source_line_segment_key"))


def _lineage_external_anchor_node_ids(
    edge: object,
    *,
    spec_nodes_by_id: Mapping[str, DiagramNode],
    grouped_room_ids: Mapping[str, tuple[str, ...]],
    upstream_facts: Mapping[str, _UpstreamFacts],
) -> tuple[str, ...]:
    """Find pre-adjudication external devices hidden in a projected edge.

    Display projection represents each feeder segment as its own direct line
    edge.  The source segment remains a physical, independently classified
    external device; traversing through it would merge unrelated station
    branches into one component.  Only frozen node attributes/type and upstream
    evidence are accepted here.  Results produced by this adjudicator are
    filtered by ``_coerce_upstream_fact`` and cannot bootstrap a later cut in
    the same run.
    """

    empty_fact = _UpstreamFacts()
    anchors: set[str] = set()
    for node_id in _source_line_segment_node_ids(edge):
        node = spec_nodes_by_id.get(node_id)
        if node is None:
            continue
        room_ids = _current_room_ids(node, grouped_room_ids=grouped_room_ids)
        fact = upstream_facts.get(node_id, empty_fact)
        if room_ids or fact.room_ids:
            continue
        if (
            _has_external_attribute(node)
            or _is_clear_external_type(node)
            or fact.external_anchor
        ):
            anchors.add(node_id)
    return tuple(sorted(anchors))


def _current_room_ids(
    node: DiagramNode,
    *,
    grouped_room_ids: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    # A boundary stub's room-like value is context, not local membership.
    if _is_boundary_context(node):
        return ()
    values = set(grouped_room_ids.get(node.node_id, ()))
    for key in _ROOM_ATTRIBUTE_KEYS:
        value = node.attributes.get(key)
        if value not in (None, ""):
            values.add(str(value))
    return tuple(sorted(values))


def _finite_components(
    candidate_node_ids: set[str],
    adjacency: Mapping[str, set[str]],
) -> tuple[tuple[str, ...], ...]:
    remaining = set(candidate_node_ids)
    result: list[tuple[str, ...]] = []
    while remaining:
        start = min(remaining)
        stack = [start]
        members: set[str] = set()
        while stack:
            node_id = stack.pop()
            if node_id in members:
                continue
            members.add(node_id)
            remaining.discard(node_id)
            stack.extend(
                sorted(
                    adjacency.get(node_id, set()) & candidate_node_ids - members,
                    reverse=True,
                )
            )
        result.append(tuple(sorted(members)))
    return tuple(sorted(result))


@dataclass(frozen=True)
class RoomlessComponentDecision:
    """One closed, auditable decision for a finite physical component."""

    component_id: str
    node_ids: tuple[str, ...]
    equipment_node_ids: tuple[str, ...]
    structural_node_ids: tuple[str, ...]
    exit_node_ids: tuple[str, ...]
    exit_edge_ids: tuple[str, ...]
    candidate_room_ids: tuple[str, ...]
    candidate_room_anchor_node_ids: tuple[str, ...]
    candidate_external_anchor_node_ids: tuple[str, ...]
    candidate_unplaceable_anchor_node_ids: tuple[str, ...]
    unresolved_exit_node_ids: tuple[str, ...]
    contradictory_anchor_node_ids: tuple[str, ...]
    decision_code: str
    adjudicated_classification: str
    drawing_disposition: str
    reason_code: str
    all_exits_closed: bool
    evidence_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.component_id or not self.node_ids:
            raise ValueError("roomless component decisions require an ID and members")
        for field_name in (
            "node_ids",
            "equipment_node_ids",
            "structural_node_ids",
            "exit_node_ids",
            "exit_edge_ids",
            "candidate_room_ids",
            "candidate_room_anchor_node_ids",
            "candidate_external_anchor_node_ids",
            "candidate_unplaceable_anchor_node_ids",
            "unresolved_exit_node_ids",
            "contradictory_anchor_node_ids",
            "evidence_codes",
        ):
            object.__setattr__(self, field_name, _stable_strings(getattr(self, field_name)))
        if self.adjudicated_classification not in _VALID_CLASSIFICATIONS:
            raise ValueError("invalid roomless component classification")
        if self.drawing_disposition not in _VALID_DISPOSITIONS:
            raise ValueError("invalid roomless component drawing disposition")

    @property
    def member_node_ids(self) -> tuple[str, ...]:
        return self.node_ids

    @property
    def classification(self) -> str:
        return self.decision_code

    @property
    def room_anchor_ids(self) -> tuple[str, ...]:
        return self.candidate_room_ids

    @property
    def external_anchor_ids(self) -> tuple[str, ...]:
        return self.candidate_external_anchor_node_ids

    @property
    def boundary_edges(self) -> tuple[str, ...]:
        return self.exit_edge_ids

    def to_metadata(self) -> Mapping[str, object]:
        return {
            "component_id": self.component_id,
            "node_ids": self.node_ids,
            "equipment_node_ids": self.equipment_node_ids,
            "structural_node_ids": self.structural_node_ids,
            "exit_node_ids": self.exit_node_ids,
            "exit_edge_ids": self.exit_edge_ids,
            "candidate_room_ids": self.candidate_room_ids,
            "candidate_room_anchor_node_ids": self.candidate_room_anchor_node_ids,
            "candidate_external_anchor_node_ids": (
                self.candidate_external_anchor_node_ids
            ),
            "candidate_unplaceable_anchor_node_ids": (
                self.candidate_unplaceable_anchor_node_ids
            ),
            "unresolved_exit_node_ids": self.unresolved_exit_node_ids,
            "contradictory_anchor_node_ids": self.contradictory_anchor_node_ids,
            "decision_code": self.decision_code,
            "adjudicated_classification": self.adjudicated_classification,
            "drawing_disposition": self.drawing_disposition,
            "reason_code": self.reason_code,
            "all_exits_closed": self.all_exits_closed,
            "evidence_codes": self.evidence_codes,
        }


@dataclass(frozen=True)
class RoomlessComponentAdjudication:
    evidence_by_node: Mapping[str, object]
    component_decisions: tuple[RoomlessComponentDecision, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evidence_by_node",
            MappingProxyType(dict(sorted(self.evidence_by_node.items()))),
        )
        object.__setattr__(
            self, "component_decisions", tuple(self.component_decisions)
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


def _component_outcome(
    *,
    room_ids: tuple[str, ...],
    external_anchor_node_ids: tuple[str, ...],
    unplaceable_anchor_node_ids: tuple[str, ...],
    exit_node_ids: tuple[str, ...],
    unresolved_exit_node_ids: tuple[str, ...],
    contradictory_anchor_node_ids: tuple[str, ...],
    has_internal_edges: bool,
) -> tuple[str, str, str, str, tuple[str, ...], bool]:
    all_exits_closed = not unresolved_exit_node_ids
    has_external = bool(external_anchor_node_ids)
    has_unplaceable = bool(unplaceable_anchor_node_ids)

    if contradictory_anchor_node_ids:
        return (
            "ANCHOR_EVIDENCE_CONFLICT",
            INSUFFICIENT_EVIDENCE,
            DRAW_REVIEW,
            "COMPONENT_CONTRADICTORY_ANCHOR",
            ("ANCHOR_EVIDENCE_CONFLICT",),
            False,
        )
    if len(room_ids) > 1:
        return (
            "MULTI_ROOM_CONFLICT",
            INSUFFICIENT_EVIDENCE,
            DRAW_REVIEW,
            "MULTI_ROOM_ANCHOR_CONFLICT",
            ("MULTI_ROOM_CONFLICT",),
            all_exits_closed,
        )
    if has_external and has_unplaceable:
        return (
            "EXTERNAL_UNPLACEABLE_CONFLICT",
            INSUFFICIENT_EVIDENCE,
            DRAW_REVIEW,
            "COMPONENT_EXTERNAL_UNPLACEABLE_CONFLICT",
            ("EXTERNAL_UNPLACEABLE_CONFLICT",),
            all_exits_closed,
        )
    if not room_ids and not has_external and not has_unplaceable:
        if not exit_node_ids:
            reason_code = (
                "DISCONNECTED_ROOMLESS_COMPONENT"
                if has_internal_edges
                else "ISOLATED_ROOMLESS_COMPONENT"
            )
            topology_code = (
                "DISCONNECTED_FINITE_COMPONENT"
                if has_internal_edges
                else "TRULY_ISOLATED_COMPONENT"
            )
            return (
                UNPLACEABLE_COMPONENT,
                INSUFFICIENT_EVIDENCE,
                DEFER,
                reason_code,
                (UNPLACEABLE_COMPONENT, topology_code),
                True,
            )
        return (
            INSUFFICIENT_EVIDENCE,
            INSUFFICIENT_EVIDENCE,
            DRAW_REVIEW,
            "NO_DECISIVE_COMPONENT_ANCHOR",
            ("NO_ANCHOR_COMPONENT",),
            False,
        )
    if not all_exits_closed:
        return (
            "INCOMPLETE_EXIT_CLOSURE",
            INSUFFICIENT_EVIDENCE,
            DRAW_REVIEW,
            "COMPONENT_EXIT_CLOSURE_INCOMPLETE",
            ("INCOMPLETE_EXIT_CLOSURE",),
            False,
        )
    if has_external and room_ids:
        return (
            BOUNDARY_CONTEXT,
            CONFIRMED_EXTERNAL,
            DRAW,
            "UNIQUE_ROOM_EXTERNAL_BOUNDARY",
            (BOUNDARY_CONTEXT, "ROOM_EXTERNAL_BOUNDARY"),
            True,
        )
    if has_external:
        return (
            CONFIRMED_EXTERNAL,
            CONFIRMED_EXTERNAL,
            DRAW,
            "COMPLETE_EXTERNAL_ANCHOR_CLOSURE",
            (BOUNDARY_CONTEXT, "EXTERNAL_CLOSURE"),
            True,
        )
    if room_ids:
        return (
            ROOM_REQUIRED_BUT_UNASSIGNED,
            ROOM_REQUIRED_BUT_UNASSIGNED,
            DEFER,
            "COMPLETE_UNIQUE_ROOM_CLOSURE",
            (ROOM_REQUIRED_BUT_UNASSIGNED, "UNIQUE_ROOM_INTERNAL_CLOSURE"),
            True,
        )
    return (
        UNPLACEABLE_COMPONENT,
        INSUFFICIENT_EVIDENCE,
        DEFER,
        "COMPONENT_UPSTREAM_UNPLACEABLE",
        (UNPLACEABLE_COMPONENT,),
        True,
    )


def adjudicate_roomless_components(
    spec: DiagramSpec,
    source_display_graph: DisplayGraph,
    *,
    upstream_evidence: Mapping[str, object] | None = None,
) -> RoomlessComponentAdjudication:
    """Adjudicate roomless physical components without bounded-hop inference.

    Every decisive component result requires complete closure of all physical
    exits.  A single unresolved exit keeps the component in review.  Components
    with no exits and no anchors are truly isolated and deferred without
    inventing a room or an external path.
    """

    if source_display_graph.source_diagram_id != spec.diagram_id:
        raise ValueError("roomless adjudication inputs refer to different diagrams")

    stable_nodes = tuple(sorted(source_display_graph.nodes, key=lambda item: item.node_id))
    stable_edges = tuple(sorted(source_display_graph.edges, key=lambda item: item.edge_id))
    physical_edges = tuple(
        edge for edge in stable_edges if _edge_carries_physical_topology(edge)
    )
    nodes_by_id = {node.node_id: node for node in stable_nodes}
    spec_nodes_by_id = {node.node_id: node for node in spec.nodes}

    grouped_rooms: dict[str, set[str]] = {}
    for group in source_display_graph.room_groups:
        for member in group.members:
            grouped_rooms.setdefault(member.node_id, set()).add(group.room_id)
    grouped_room_ids = {
        node_id: tuple(sorted(values)) for node_id, values in grouped_rooms.items()
    }
    current_rooms = {
        node.node_id: _current_room_ids(node, grouped_room_ids=grouped_room_ids)
        for node in stable_nodes
    }

    upstream_values = upstream_evidence or {}
    upstream_facts = {
        str(node_id): _coerce_upstream_fact(value, spec=spec)
        for node_id, value in upstream_values.items()
    }
    empty_fact = _UpstreamFacts()

    lineage_external_anchors_by_edge = {
        edge.edge_id: anchor_ids
        for edge in physical_edges
        if (
            anchor_ids := _lineage_external_anchor_node_ids(
                edge,
                spec_nodes_by_id=spec_nodes_by_id,
                grouped_room_ids=grouped_room_ids,
                upstream_facts=upstream_facts,
            )
        )
    }

    external_anchor_node_ids = {
        node.node_id
        for node in stable_nodes
        if not current_rooms[node.node_id]
        and (
            _has_external_attribute(node)
            or _is_clear_external_type(node)
            or upstream_facts.get(node.node_id, empty_fact).external_anchor
        )
    }
    candidate_node_ids = {
        node.node_id
        for node in stable_nodes
        if node.kind in _PHYSICAL_NODE_KINDS
        and not current_rooms[node.node_id]
        and node.node_id not in external_anchor_node_ids
    }
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in nodes_by_id}
    incident_edges: dict[str, list[object]] = {node_id: [] for node_id in nodes_by_id}
    for edge in physical_edges:
        # A projected edge that contracts an independently confirmed external
        # device is a component boundary, not a transparent internal link.
        # Keep it in incident_edges so both sides retain complete physical
        # exit lineage and no bypass is fabricated.
        if edge.edge_id not in lineage_external_anchors_by_edge:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
        incident_edges[edge.source].append(edge)
        incident_edges[edge.target].append(edge)

    raw_components = _finite_components(candidate_node_ids, adjacency)
    components = tuple(
        members
        for members in raw_components
        if any(nodes_by_id[node_id].kind == "equipment" for node_id in members)
    )

    decisions: list[RoomlessComponentDecision] = []
    evidence_by_node: dict[str, object] = {
        node_id: fact.original_value
        for node_id, fact in upstream_facts.items()
        if node_id in nodes_by_id and fact.preserve_exact
    }
    for component_index, members in enumerate(components, start=1):
        component_id = f"roomless-component-{component_index:04d}"
        member_set = set(members)
        exit_node_ids: set[str] = set()
        exit_edge_ids: set[str] = set()
        lineage_external_anchor_ids: set[str] = set()
        lineage_closed_exit_node_ids: set[str] = set()
        for node_id in members:
            for edge in incident_edges[node_id]:
                other_id = edge.target if edge.source == node_id else edge.source
                if other_id not in member_set:
                    exit_node_ids.add(other_id)
                    exit_edge_ids.add(edge.edge_id)
                    edge_lineage_anchors = lineage_external_anchors_by_edge.get(
                        edge.edge_id, ()
                    )
                    if edge_lineage_anchors:
                        lineage_external_anchor_ids.update(edge_lineage_anchors)
                        lineage_closed_exit_node_ids.add(other_id)

        anchor_scope = set(members) | exit_node_ids
        room_anchor_ids: set[str] = set()
        external_anchor_ids: set[str] = set(lineage_external_anchor_ids)
        unplaceable_anchor_ids: set[str] = set()
        room_ids: set[str] = set()
        contradictory_anchor_ids: set[str] = set()
        for node_id in sorted(anchor_scope):
            node = nodes_by_id[node_id]
            fact = upstream_facts.get(node_id, empty_fact)
            node_rooms = set(current_rooms[node_id]) | set(fact.room_ids)
            node_external = (
                _has_external_attribute(node)
                or (_is_clear_external_type(node) and not node_rooms)
                or fact.external_anchor
            )
            if node_rooms:
                room_anchor_ids.add(node_id)
                room_ids.update(node_rooms)
            if node_external:
                external_anchor_ids.add(node_id)
            if node_id in member_set and fact.unplaceable_anchor:
                unplaceable_anchor_ids.add(node_id)
            if node_rooms and node_external:
                contradictory_anchor_ids.add(node_id)

        unresolved_exit_ids = {
            node_id
            for node_id in exit_node_ids
            if node_id not in room_anchor_ids
            and node_id not in external_anchor_ids
            and node_id not in lineage_closed_exit_node_ids
        }
        has_internal_edges = any(
            edge.source in member_set and edge.target in member_set
            for edge in physical_edges
        )
        (
            decision_code,
            classification,
            disposition,
            reason_code,
            component_codes,
            all_exits_closed,
        ) = _component_outcome(
            room_ids=tuple(sorted(room_ids)),
            external_anchor_node_ids=tuple(sorted(external_anchor_ids)),
            unplaceable_anchor_node_ids=tuple(sorted(unplaceable_anchor_ids)),
            exit_node_ids=tuple(sorted(exit_node_ids)),
            unresolved_exit_node_ids=tuple(sorted(unresolved_exit_ids)),
            contradictory_anchor_node_ids=tuple(sorted(contradictory_anchor_ids)),
            has_internal_edges=has_internal_edges,
        )
        decision = RoomlessComponentDecision(
            component_id=component_id,
            node_ids=members,
            equipment_node_ids=tuple(
                node_id
                for node_id in members
                if nodes_by_id[node_id].kind == "equipment"
            ),
            structural_node_ids=tuple(
                node_id
                for node_id in members
                if nodes_by_id[node_id].kind != "equipment"
            ),
            exit_node_ids=tuple(sorted(exit_node_ids)),
            exit_edge_ids=tuple(sorted(exit_edge_ids)),
            candidate_room_ids=tuple(sorted(room_ids)),
            candidate_room_anchor_node_ids=tuple(sorted(room_anchor_ids)),
            candidate_external_anchor_node_ids=tuple(sorted(external_anchor_ids)),
            candidate_unplaceable_anchor_node_ids=tuple(
                sorted(unplaceable_anchor_ids)
            ),
            unresolved_exit_node_ids=tuple(sorted(unresolved_exit_ids)),
            contradictory_anchor_node_ids=tuple(sorted(contradictory_anchor_ids)),
            decision_code=decision_code,
            adjudicated_classification=classification,
            drawing_disposition=disposition,
            reason_code=reason_code,
            all_exits_closed=all_exits_closed,
            evidence_codes=tuple(
                sorted(
                    set(component_codes)
                    | (
                        {"EXTERNAL_COLLAPSED_LINEAGE_BOUNDARY"}
                        if lineage_external_anchor_ids
                        else set()
                    )
                )
            ),
        )
        decisions.append(decision)

        for node_id in members:
            fact = upstream_facts.get(node_id, empty_fact)
            if fact.preserve_exact:
                continue
            direct = bool(fact.direct_classification)
            node_classification = (
                fact.direct_classification if direct else classification
            )
            node_disposition = fact.direct_disposition if direct else disposition
            node_reason = fact.direct_reason_code if direct else reason_code
            values = dict(fact.payload)
            values.update(
                {
                    "node_id": node_id,
                    "adjudicated_classification": node_classification,
                    "drawing_disposition": node_disposition,
                    "adjudication_reason_code": node_reason,
                    "component_id": component_id,
                    "evidence_codes": tuple(
                        sorted(
                            set(fact.evidence_codes)
                            | set(decision.evidence_codes)
                        )
                    ),
                    "source": fact.source if direct else _COMPONENT_SOURCE,
                    "candidate_room_ids": decision.candidate_room_ids,
                    "candidate_anchor_node_ids": tuple(
                        sorted(room_anchor_ids | external_anchor_ids)
                    ),
                    "candidate_room_anchor_node_ids": (
                        decision.candidate_room_anchor_node_ids
                    ),
                    "candidate_external_anchor_node_ids": (
                        decision.candidate_external_anchor_node_ids
                    ),
                    "candidate_unplaceable_anchor_node_ids": (
                        decision.candidate_unplaceable_anchor_node_ids
                    ),
                    "component_node_ids": decision.node_ids,
                    "exit_node_ids": decision.exit_node_ids,
                    "unresolved_exit_node_ids": decision.unresolved_exit_node_ids,
                    "all_exits_closed": decision.all_exits_closed,
                }
            )
            evidence_by_node[node_id] = MappingProxyType(values)

    decision_counts = Counter(item.decision_code for item in decisions)
    metadata: Mapping[str, object] = {
        "schema_version": ROOMLESS_COMPONENT_SCHEMA_VERSION,
        "source_diagram_id": source_display_graph.source_diagram_id,
        "component_count": len(decisions),
        "adjudicated_node_count": len(evidence_by_node),
        "physical_edge_count": len(physical_edges),
        "ignored_nonphysical_edge_count": len(stable_edges) - len(physical_edges),
        "external_lineage_boundary_edge_count": len(
            lineage_external_anchors_by_edge
        ),
        "external_lineage_boundary_edge_ids": tuple(
            sorted(lineage_external_anchors_by_edge)
        ),
        "decision_counts": dict(sorted(decision_counts.items())),
        "unknown_upstream_node_ids": tuple(
            sorted(set(upstream_facts) - set(nodes_by_id))
        ),
    }
    return RoomlessComponentAdjudication(
        evidence_by_node=evidence_by_node,
        component_decisions=tuple(decisions),
        metadata=metadata,
    )


__all__ = [
    "BOUNDARY_CONTEXT",
    "ROOMLESS_COMPONENT_SCHEMA_VERSION",
    "RoomlessComponentAdjudication",
    "RoomlessComponentDecision",
    "UNPLACEABLE_COMPONENT",
    "adjudicate_roomless_components",
]
