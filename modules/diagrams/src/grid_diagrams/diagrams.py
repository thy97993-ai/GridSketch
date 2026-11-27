"""Pure builders for the four task-2_3 business diagram specifications."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from .models import (
    Diagnostic,
    DiagnosticSeverity,
    EquipmentOperatingState,
    IncidenceTopology,
    NodeKey,
    NodeKind,
    NodeScope,
    OperatingSnapshot,
    ResolvedFeeder,
    ResolvedStation,
    TopologyEdge,
    TopologyEdgeKind,
    TopologyNode,
)
from .tie_catalog import TieRelationCatalog


DIAGRAM_SCHEMA_VERSION = "1.0.0"
DISTRIBUTION_BUSBAR_TYPE_CODE = "1710"
DISTRIBUTION_TRANSFORMER_TYPE_CODE = "1703"
# Model equipment classes whose electrical role is a bounded room-local shunt
# rather than a continuation of the feeder backbone.  This is a dataset-wide
# semantic guard, not a feeder, room, coordinate, or equipment-ID exception.
DERIVABLE_ROOM_LOCAL_EQUIPMENT_TYPE_CODES = frozenset({"1323", "1709"})


def _frozen_mapping(values: Mapping[str, object] | None) -> Mapping[str, object]:
    return MappingProxyType(dict(values or {}))


@dataclass(frozen=True)
class DiagramNode:
    node_id: str
    raw_id: str
    kind: str
    scope: str
    label: str
    symbol_key: str
    feeder_id: str | None = None
    station_id: str | None = None
    source_row_ids: tuple[str, ...] = ()
    attributes: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id or not isinstance(self.raw_id, str):
            raise ValueError("diagram node IDs must be non-empty strings")
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))
        object.__setattr__(self, "attributes", _frozen_mapping(self.attributes))


@dataclass(frozen=True)
class DiagramEdge:
    edge_id: str
    source: str
    target: str
    kind: str
    physical: bool
    label: str | None = None
    source_row_ids: tuple[str, ...] = ()
    evidence_edge_ids: tuple[str, ...] = ()
    attributes: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.edge_id or not self.source or not self.target:
            raise ValueError("diagram edges require stable IDs and endpoints")
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))
        object.__setattr__(self, "evidence_edge_ids", tuple(self.evidence_edge_ids))
        object.__setattr__(self, "attributes", _frozen_mapping(self.attributes))


@dataclass(frozen=True)
class RoomMembershipEvidence:
    """Traceable model-only reason for one node's room resolution."""

    node_id: str
    room_id: str | None
    source: str
    reason_code: str
    candidate_room_ids: tuple[str, ...] = ()
    evidence_edge_ids: tuple[str, ...] = ()
    source_row_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_room_ids", tuple(sorted(set(self.candidate_room_ids)))
        )
        object.__setattr__(
            self, "evidence_edge_ids", tuple(sorted(set(self.evidence_edge_ids)))
        )
        object.__setattr__(
            self, "source_row_ids", tuple(sorted(set(self.source_row_ids)))
        )


@dataclass(frozen=True)
class RoomMembershipResolution:
    """One canonical room-membership result shared by grouping and layout."""

    room_by_node: Mapping[str, str]
    evidence_by_node: Mapping[str, RoomMembershipEvidence]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "room_by_node",
            MappingProxyType(dict(sorted(self.room_by_node.items()))),
        )
        object.__setattr__(
            self,
            "evidence_by_node",
            MappingProxyType(dict(sorted(self.evidence_by_node.items()))),
        )


def _room_membership_boundary(node: DiagramNode) -> bool:
    return bool(
        node.attributes.get("display_role") == "external_feeder_boundary"
        or node.attributes.get("view_role") == "boundary_stub"
    )


def _room_membership_edge_is_valid(edge: DiagramEdge) -> bool:
    return bool(
        edge.attributes.get("display_edge_role") == "junction_spoke"
        and edge.evidence_edge_ids
    )


def resolve_room_memberships(
    nodes: Iterable[DiagramNode],
    edges: Iterable[DiagramEdge],
) -> RoomMembershipResolution:
    """Resolve visual room ownership once from bounded model evidence.

    SQL ``room_id`` values are the fixed seed.  Unowned connectivity nodes are
    evaluated once against those explicit seeds; derived connectivity nodes are
    never reused to recruit another connectivity node.  Roomless equipment is
    then evaluated once against the fixed explicit-plus-derived connectivity
    base.  Every supporting edge must be an evidence-backed junction spoke and
    every supporting connectivity node must agree on one room.  No target SVG,
    feeder-chain traversal, equipment ID, room ID, or feeder ID is used.  The
    only equipment-side automatic rule is the dataset-wide semantic class for
    bounded room-local shunt devices; ordinary feeder-continuation equipment
    always requires explicit room ownership.
    """

    stable_nodes = tuple(sorted(nodes, key=lambda item: item.node_id))
    stable_edges = tuple(sorted(edges, key=lambda item: item.edge_id))
    nodes_by_id = {node.node_id: node for node in stable_nodes}
    incident_edges: dict[str, list[DiagramEdge]] = {
        node.node_id: [] for node in stable_nodes
    }
    for edge in stable_edges:
        if edge.source in incident_edges and edge.target in incident_edges:
            incident_edges[edge.source].append(edge)
            incident_edges[edge.target].append(edge)

    room_by_node: dict[str, str] = {}
    evidence_by_node: dict[str, RoomMembershipEvidence] = {}
    explicit_room_by_node: dict[str, str] = {}
    for node in stable_nodes:
        raw_room = node.attributes.get("room_id")
        room_id = str(raw_room) if raw_room not in (None, "") else None
        if _room_membership_boundary(node):
            if room_id is not None:
                room_by_node[node.node_id] = room_id
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=room_id,
                source="boundary_context",
                reason_code="BOUNDARY_CONTEXT_NOT_LOCAL_MEMBERSHIP",
                candidate_room_ids=(room_id,) if room_id else (),
                source_row_ids=node.source_row_ids,
            )
        elif room_id is not None:
            explicit_room_by_node[node.node_id] = room_id
            room_by_node[node.node_id] = room_id
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=room_id,
                source="sql_room_id",
                reason_code="EXPLICIT_SQL_ROOM",
                candidate_room_ids=(room_id,),
                source_row_ids=node.source_row_ids,
            )

    derived_connectivity_room: dict[str, str] = {}
    for node in stable_nodes:
        if (
            node.kind != "connectivity_node"
            or node.node_id in room_by_node
            or _room_membership_boundary(node)
        ):
            continue
        supporting_edges: list[DiagramEdge] = []
        candidate_rooms: set[str] = set()
        for edge in incident_edges[node.node_id]:
            if not _room_membership_edge_is_valid(edge):
                continue
            neighbor = edge.target if edge.source == node.node_id else edge.source
            room_id = explicit_room_by_node.get(neighbor)
            if room_id is not None:
                candidate_rooms.add(room_id)
                supporting_edges.append(edge)
        if len(candidate_rooms) == 1:
            room_id = next(iter(candidate_rooms))
            derived_connectivity_room[node.node_id] = room_id
            room_by_node[node.node_id] = room_id
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=room_id,
                source="topology_neighbor_consensus",
                reason_code="UNIQUE_EXPLICIT_ROOM_NEIGHBOR",
                candidate_room_ids=(room_id,),
                evidence_edge_ids=tuple(
                    evidence_id
                    for edge in supporting_edges
                    for evidence_id in edge.evidence_edge_ids
                ),
                source_row_ids=tuple(
                    source_row_id
                    for edge in supporting_edges
                    for source_row_id in edge.source_row_ids
                ),
            )
        else:
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=None,
                source="unassigned",
                reason_code=(
                    "CONFLICTING_EXPLICIT_ROOM_SEEDS"
                    if len(candidate_rooms) > 1
                    else "NO_EXPLICIT_ROOM_SEED"
                ),
                candidate_room_ids=tuple(candidate_rooms),
                evidence_edge_ids=tuple(
                    evidence_id
                    for edge in supporting_edges
                    for evidence_id in edge.evidence_edge_ids
                ),
                source_row_ids=node.source_row_ids,
            )

    connectivity_room_by_node = {
        node_id: room_id
        for node_id, room_id in room_by_node.items()
        if nodes_by_id[node_id].kind == "connectivity_node"
    }
    for node in stable_nodes:
        if (
            node.kind != "equipment"
            or node.node_id in room_by_node
            or _room_membership_boundary(node)
        ):
            continue
        edges_for_node = incident_edges[node.node_id]
        neighbors = tuple(
            edge.target if edge.source == node.node_id else edge.source
            for edge in edges_for_node
        )
        candidate_rooms = {
            connectivity_room_by_node[neighbor]
            for neighbor in neighbors
            if neighbor in connectivity_room_by_node
        }
        equipment_type_code = str(
            node.attributes.get("equipment_type_code") or node.symbol_key
        )
        if equipment_type_code not in DERIVABLE_ROOM_LOCAL_EQUIPMENT_TYPE_CODES:
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=None,
                source="unassigned",
                reason_code=(
                    "NO_TOPOLOGY_EVIDENCE"
                    if not edges_for_node
                    else "EQUIPMENT_CLASS_REQUIRES_EXPLICIT_ROOM"
                ),
                candidate_room_ids=tuple(candidate_rooms),
                evidence_edge_ids=tuple(
                    evidence_id
                    for edge in edges_for_node
                    for evidence_id in edge.evidence_edge_ids
                ),
                source_row_ids=node.source_row_ids,
            )
            continue
        valid_complete_chain = bool(edges_for_node) and all(
            _room_membership_edge_is_valid(edge) for edge in edges_for_node
        ) and all(
            neighbor in nodes_by_id
            and nodes_by_id[neighbor].kind == "connectivity_node"
            and neighbor in connectivity_room_by_node
            for neighbor in neighbors
        )
        if valid_complete_chain and len(candidate_rooms) == 1:
            room_id = next(iter(candidate_rooms))
            room_by_node[node.node_id] = room_id
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=room_id,
                source="bounded_model_topology",
                reason_code="COMPLETE_UNIQUE_JUNCTION_ROOM_CHAIN",
                candidate_room_ids=(room_id,),
                evidence_edge_ids=tuple(
                    evidence_id
                    for edge in edges_for_node
                    for evidence_id in edge.evidence_edge_ids
                ),
                source_row_ids=tuple(
                    source_row_id
                    for edge in edges_for_node
                    for source_row_id in edge.source_row_ids
                ),
            )
        else:
            if not edges_for_node:
                reason_code = "NO_TOPOLOGY_EVIDENCE"
            elif any(
                not _room_membership_edge_is_valid(edge) for edge in edges_for_node
            ):
                reason_code = "UNSUPPORTED_MEMBERSHIP_EDGE"
            elif len(candidate_rooms) > 1:
                reason_code = "CONFLICTING_CONNECTIVITY_ROOM_ASSIGNMENTS"
            else:
                reason_code = "INCOMPLETE_CONNECTIVITY_ROOM_ASSIGNMENT"
            evidence_by_node[node.node_id] = RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=None,
                source="unassigned",
                reason_code=reason_code,
                candidate_room_ids=tuple(candidate_rooms),
                evidence_edge_ids=tuple(
                    evidence_id
                    for edge in edges_for_node
                    for evidence_id in edge.evidence_edge_ids
                ),
                source_row_ids=node.source_row_ids,
            )

    for node in stable_nodes:
        evidence_by_node.setdefault(
            node.node_id,
            RoomMembershipEvidence(
                node_id=node.node_id,
                room_id=None,
                source="unassigned",
                reason_code="NO_ROOM_RESOLUTION_RULE",
                source_row_ids=node.source_row_ids,
            ),
        )
    return RoomMembershipResolution(room_by_node, evidence_by_node)


def apply_visual_room_memberships(
    nodes: Iterable[DiagramNode],
    edges: Iterable[DiagramEdge],
) -> tuple[tuple[DiagramNode, ...], Mapping[str, str]]:
    """Attach the canonical model-only room resolution as layout metadata."""

    stable_nodes = tuple(nodes)
    stable_edges = tuple(edges)
    resolution = resolve_room_memberships(stable_nodes, stable_edges)
    visual_rooms = {
        node_id: room_id for node_id, room_id in resolution.room_by_node.items()
        if resolution.evidence_by_node[node_id].source != "boundary_context"
    }
    updated_nodes: list[DiagramNode] = []
    for node in stable_nodes:
        attributes = dict(node.attributes)
        attributes.pop("visual_room_id", None)
        attributes.pop("visual_room_source", None)
        attributes.pop("visual_room_reason_code", None)
        if node.node_id in visual_rooms:
            evidence = resolution.evidence_by_node[node.node_id]
            attributes["visual_room_id"] = resolution.room_by_node[node.node_id]
            attributes["visual_room_source"] = evidence.source
            attributes["visual_room_reason_code"] = evidence.reason_code
        updated_nodes.append(replace(node, attributes=attributes))
    return tuple(updated_nodes), MappingProxyType(visual_rooms)
@dataclass(frozen=True)
class BoundaryPort:
    """One evidence-backed connection crossing a room-group boundary."""

    port_id: str
    room_id: str
    internal_node_id: str
    external_node_id: str
    display_edge_id: str
    connectivity_node_key: str | None = None
    evidence_edge_ids: tuple[str, ...] = ()
    source_row_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            (
                self.port_id,
                self.room_id,
                self.internal_node_id,
                self.external_node_id,
                self.display_edge_id,
            )
        ):
            raise ValueError("room boundary ports require stable IDs and endpoints")
        if self.internal_node_id == self.external_node_id:
            raise ValueError("room boundary ports must cross the room boundary")
        object.__setattr__(self, "evidence_edge_ids", tuple(self.evidence_edge_ids))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))


@dataclass(frozen=True)
class BayGroup:
    """One topology-derived circuit attached to a room bus backbone."""

    bay_id: str
    parent_room_id: str
    role: str
    bus_group_ids: tuple[str, ...]
    bus_attachment_node_ids: tuple[str, ...]
    members: tuple[DiagramNode, ...]
    internal_edges: tuple[DiagramEdge, ...]
    bus_connection_edges: tuple[DiagramEdge, ...]
    boundary_ports: tuple[BoundaryPort, ...]
    classification_basis: str

    def __post_init__(self) -> None:
        if not self.bay_id or not self.parent_room_id or not self.role:
            raise ValueError("bay groups require stable identity and role")
        for name in (
            "bus_group_ids",
            "bus_attachment_node_ids",
            "members",
            "internal_edges",
            "bus_connection_edges",
            "boundary_ports",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if (
            not self.bus_group_ids
            or not self.bus_attachment_node_ids
            or not self.bus_connection_edges
            or not self.classification_basis
        ):
            raise ValueError("bay groups require a bus attachment")
        if len(self.bus_group_ids) != len(set(self.bus_group_ids)):
            raise ValueError("bay group contains duplicate bus group references")
        if len(self.bus_attachment_node_ids) != len(
            set(self.bus_attachment_node_ids)
        ):
            raise ValueError("bay group contains duplicate bus attachment nodes")

        member_ids = {node.node_id for node in self.members}
        if not member_ids or len(member_ids) != len(self.members):
            raise ValueError("bay groups require unique member nodes")
        if any(
            edge.source not in member_ids or edge.target not in member_ids
            for edge in self.internal_edges
        ):
            raise ValueError("bay group internal edge leaves the bay")
        attachment_ids = set(self.bus_attachment_node_ids)
        if any(
            not (
                (edge.source in member_ids and edge.target in attachment_ids)
                or (edge.target in member_ids and edge.source in attachment_ids)
            )
            for edge in self.bus_connection_edges
        ):
            raise ValueError("bay group has an invalid bus connection edge")
        if any(port.internal_node_id not in member_ids for port in self.boundary_ports):
            raise ValueError("bay group has a boundary port outside the bay")


@dataclass(frozen=True)
class BusGroup:
    """One physical busbar backbone and the bays attached to it."""

    bus_group_id: str
    parent_room_id: str
    busbar_nodes: tuple[DiagramNode, ...]
    backbone_junction_nodes: tuple[DiagramNode, ...]
    backbone_edges: tuple[DiagramEdge, ...]
    bay_ids: tuple[str, ...]
    direct_boundary_ports: tuple[BoundaryPort, ...] = ()

    def __post_init__(self) -> None:
        if not self.bus_group_id or not self.parent_room_id:
            raise ValueError("bus groups require stable identity and parent room")
        for name in (
            "busbar_nodes",
            "backbone_junction_nodes",
            "backbone_edges",
            "bay_ids",
            "direct_boundary_ports",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.busbar_nodes:
            raise ValueError("bus groups require at least one physical busbar")
        if any(
            str(node.attributes.get("equipment_type_code"))
            != DISTRIBUTION_BUSBAR_TYPE_CODE
            for node in self.busbar_nodes
        ):
            raise ValueError("bus group contains a non-busbar equipment node")
        if any(
            node.kind != "connectivity_node"
            for node in self.backbone_junction_nodes
        ):
            raise ValueError("bus backbone junctions must be connectivity nodes")

        backbone_ids = {
            node.node_id
            for node in (*self.busbar_nodes, *self.backbone_junction_nodes)
        }
        if len(backbone_ids) != len(self.busbar_nodes) + len(
            self.backbone_junction_nodes
        ):
            raise ValueError("bus group contains duplicate backbone nodes")
        if any(
            edge.source not in backbone_ids or edge.target not in backbone_ids
            for edge in self.backbone_edges
        ):
            raise ValueError("bus backbone edge leaves the bus group")
        if len(self.bay_ids) != len(set(self.bay_ids)):
            raise ValueError("bus group contains duplicate bay references")
        if any(
            port.internal_node_id not in backbone_ids
            for port in self.direct_boundary_ports
        ):
            raise ValueError("direct bus boundary port leaves the bus backbone")


@dataclass(frozen=True)
class RoomGroup:
    """One room's display members, internal edges, and external interfaces."""

    room_id: str
    members: tuple[DiagramNode, ...]
    internal_edges: tuple[DiagramEdge, ...]
    boundary_ports: tuple[BoundaryPort, ...]
    explicit_member_node_ids: tuple[str, ...] = ()
    derived_junction_node_ids: tuple[str, ...] = ()
    derived_equipment_node_ids: tuple[str, ...] = ()
    bus_groups: tuple[BusGroup, ...] = ()
    bay_groups: tuple[BayGroup, ...] = ()
    unassigned_member_node_ids: tuple[str, ...] = ()
    unassigned_boundary_port_ids: tuple[str, ...] = ()
    membership_basis: str = "JBS_PWEQUIPINFO.DSUBSTATION_ID"

    def __post_init__(self) -> None:
        if not self.room_id:
            raise ValueError("room groups require a room ID")
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "internal_edges", tuple(self.internal_edges))
        object.__setattr__(self, "boundary_ports", tuple(self.boundary_ports))
        object.__setattr__(
            self, "explicit_member_node_ids", tuple(self.explicit_member_node_ids)
        )
        object.__setattr__(
            self, "derived_junction_node_ids", tuple(self.derived_junction_node_ids)
        )
        object.__setattr__(
            self, "derived_equipment_node_ids", tuple(self.derived_equipment_node_ids)
        )
        object.__setattr__(self, "bus_groups", tuple(self.bus_groups))
        object.__setattr__(self, "bay_groups", tuple(self.bay_groups))
        object.__setattr__(
            self, "unassigned_member_node_ids", tuple(self.unassigned_member_node_ids)
        )
        object.__setattr__(
            self,
            "unassigned_boundary_port_ids",
            tuple(self.unassigned_boundary_port_ids),
        )

        member_ids = {node.node_id for node in self.members}
        if len(member_ids) != len(self.members):
            raise ValueError("room group contains duplicate member nodes")
        if set(self.explicit_member_node_ids) - member_ids:
            raise ValueError("room group has an unknown explicit member")
        if set(self.derived_junction_node_ids) - member_ids:
            raise ValueError("room group has an unknown derived junction member")
        if set(self.derived_equipment_node_ids) - member_ids:
            raise ValueError("room group has an unknown derived equipment member")
        if any(
            edge.source not in member_ids or edge.target not in member_ids
            for edge in self.internal_edges
        ):
            raise ValueError("room group internal edge crosses the room boundary")
        if any(
            port.room_id != self.room_id
            or port.internal_node_id not in member_ids
            or port.external_node_id in member_ids
            for port in self.boundary_ports
        ):
            raise ValueError("room group contains an invalid boundary port")
        port_ids = [port.port_id for port in self.boundary_ports]
        if len(port_ids) != len(set(port_ids)):
            raise ValueError("room group contains duplicate boundary ports")

        bus_ids = [group.bus_group_id for group in self.bus_groups]
        bay_ids = [group.bay_id for group in self.bay_groups]
        if len(bus_ids) != len(set(bus_ids)):
            raise ValueError("room group contains duplicate bus groups")
        if len(bay_ids) != len(set(bay_ids)):
            raise ValueError("room group contains duplicate bay groups")
        if any(group.parent_room_id != self.room_id for group in self.bus_groups):
            raise ValueError("room group contains a bus group from another room")
        if any(group.parent_room_id != self.room_id for group in self.bay_groups):
            raise ValueError("room group contains a bay group from another room")
        nested_edge_ids = {
            edge.edge_id
            for group in self.bus_groups
            for edge in group.backbone_edges
        } | {
            edge.edge_id
            for group in self.bay_groups
            for edge in (*group.internal_edges, *group.bus_connection_edges)
        }
        if nested_edge_ids - {edge.edge_id for edge in self.internal_edges}:
            raise ValueError("bus or bay group references a non-room internal edge")

        known_bus_ids = set(bus_ids)
        known_bay_ids = set(bay_ids)
        bus_backbone_by_group = {
            group.bus_group_id: {
                node.node_id
                for node in (*group.busbar_nodes, *group.backbone_junction_nodes)
            }
            for group in self.bus_groups
        }
        if any(
            set(group.bus_group_ids) - known_bus_ids
            for group in self.bay_groups
        ):
            raise ValueError("bay group references an unknown bus group")
        if any(
            set(group.bus_attachment_node_ids)
            - set().union(
                *(bus_backbone_by_group[bus_id] for bus_id in group.bus_group_ids)
            )
            for group in self.bay_groups
        ):
            raise ValueError("bay group references a node outside its bus backbone")
        for bus_group in self.bus_groups:
            expected_bay_ids = {
                bay.bay_id
                for bay in self.bay_groups
                if bus_group.bus_group_id in bay.bus_group_ids
            }
            if set(bus_group.bay_ids) != expected_bay_ids:
                raise ValueError("bus and bay group references are not reciprocal")

        hierarchy_defined = bool(
            self.bus_groups
            or self.bay_groups
            or self.unassigned_member_node_ids
            or self.unassigned_boundary_port_ids
        )
        if hierarchy_defined:
            backbone_ids = set().union(*bus_backbone_by_group.values())
            bay_member_ids = [
                node.node_id for group in self.bay_groups for node in group.members
            ]
            if len(backbone_ids) != sum(
                len(values) for values in bus_backbone_by_group.values()
            ):
                raise ValueError("bus groups overlap inside one room")
            if len(bay_member_ids) != len(set(bay_member_ids)):
                raise ValueError("bay groups overlap inside one room")
            unassigned_ids = set(self.unassigned_member_node_ids)
            if (
                backbone_ids & set(bay_member_ids)
                or backbone_ids & unassigned_ids
                or set(bay_member_ids) & unassigned_ids
            ):
                raise ValueError("room hierarchy member partitions overlap")
            if backbone_ids | set(bay_member_ids) | unassigned_ids != member_ids:
                raise ValueError("room hierarchy does not cover every room member")

            assigned_port_ids = [
                port.port_id
                for group in self.bus_groups
                for port in group.direct_boundary_ports
            ] + [
                port.port_id
                for group in self.bay_groups
                for port in group.boundary_ports
            ]
            all_partitioned_port_ids = assigned_port_ids + list(
                self.unassigned_boundary_port_ids
            )
            if len(all_partitioned_port_ids) != len(set(all_partitioned_port_ids)):
                raise ValueError("room hierarchy boundary-port partitions overlap")
            if set(all_partitioned_port_ids) != set(port_ids):
                raise ValueError("room hierarchy does not cover every boundary port")


@dataclass(frozen=True)
class DisplayGraph:
    """One auditable diagram projection prepared for visual layout.

    ``DiagramSpec`` remains the complete evidence-bearing graph.  A
    ``DisplayGraph`` contains only the nodes and edges that a renderer should
    lay out for one visual projection, while every derived display edge keeps
    its source evidence identifiers.
    """

    projection_kind: str
    source_diagram_id: str
    nodes: tuple[DiagramNode, ...]
    edges: tuple[DiagramEdge, ...]
    roots: tuple[str, ...] = ()
    room_groups: tuple[RoomGroup, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.projection_kind or not self.source_diagram_id:
            raise ValueError(
                "display graphs require a projection kind and source diagram ID"
            )
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        object.__setattr__(self, "roots", tuple(self.roots))
        object.__setattr__(self, "room_groups", tuple(self.room_groups))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("display graph contains duplicate node IDs")
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("display graph contains duplicate edge IDs")
        known = set(node_ids)
        if any(
            edge.source not in known or edge.target not in known
            for edge in self.edges
        ):
            raise ValueError("display graph contains an edge with a missing endpoint")
        if any(root not in known for root in self.roots):
            raise ValueError("display graph contains an unknown layout root")
        room_ids = [group.room_id for group in self.room_groups]
        if len(room_ids) != len(set(room_ids)):
            raise ValueError("display graph contains duplicate room groups")
        grouped_node_ids = [
            node.node_id for group in self.room_groups for node in group.members
        ]
        if len(grouped_node_ids) != len(set(grouped_node_ids)):
            raise ValueError("a display node belongs to multiple room groups")
        if set(grouped_node_ids) - known:
            raise ValueError("room group contains a node outside the display graph")
        known_edge_ids = set(edge_ids)
        grouped_edge_ids = {
            edge.edge_id
            for group in self.room_groups
            for edge in group.internal_edges
        }
        port_edge_ids = {
            port.display_edge_id
            for group in self.room_groups
            for port in group.boundary_ports
        }
        if (grouped_edge_ids | port_edge_ids) - known_edge_ids:
            raise ValueError("room group contains an edge outside the display graph")


def _room_id(node: DiagramNode) -> str | None:
    value = node.attributes.get("room_id")
    if value in (None, ""):
        return None
    room_id = str(value).strip()
    return room_id or None


def _connected_components(
    node_ids: Iterable[str],
    edges: Iterable[DiagramEdge],
) -> tuple[tuple[str, ...], ...]:
    remaining = set(node_ids)
    adjacency = {node_id: set() for node_id in remaining}
    for edge in edges:
        if edge.source in remaining and edge.target in remaining:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)

    components: list[tuple[str, ...]] = []
    while remaining:
        start = min(remaining)
        stack = [start]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(sorted(adjacency[current] - component, reverse=True))
        remaining.difference_update(component)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _bay_role(
    members: Iterable[DiagramNode],
    *,
    bus_group_count: int,
    boundary_port_count: int,
) -> tuple[str, str]:
    if bus_group_count >= 2:
        return "bus_coupler", "attached_to_multiple_bus_groups"
    if any(
        str(node.attributes.get("equipment_type_code"))
        == DISTRIBUTION_TRANSFORMER_TYPE_CODE
        for node in members
    ):
        return "transformer_circuit", "contains_equipment_type_1703"
    if boundary_port_count:
        return "external_circuit", "has_room_boundary_port"
    return "internal_or_spare_circuit", "no_room_boundary_port"


def build_bus_bay_groups(room_group: RoomGroup) -> RoomGroup:
    """Partition one distribution room into bus backbones and attached bays.

    A bus backbone contains physical type-1710 busbar equipment plus any
    visible connectivity junction directly adjacent to a busbar.  Removing
    that backbone splits the remaining room-local graph into candidate bays.
    Only components with a real edge back to a bus backbone become bays;
    everything else remains explicitly unassigned instead of being inferred.
    """

    nodes_by_id = {node.node_id: node for node in room_group.members}
    busbar_ids = {
        node.node_id
        for node in room_group.members
        if str(node.attributes.get("equipment_type_code"))
        == DISTRIBUTION_BUSBAR_TYPE_CODE
    }
    if not busbar_ids:
        return replace(
            room_group,
            bus_groups=(),
            bay_groups=(),
            unassigned_member_node_ids=tuple(sorted(nodes_by_id)),
            unassigned_boundary_port_ids=tuple(
                sorted(port.port_id for port in room_group.boundary_ports)
            ),
        )

    backbone_junction_ids: set[str] = set()
    for edge in room_group.internal_edges:
        for busbar_id, neighbor_id in (
            (edge.source, edge.target),
            (edge.target, edge.source),
        ):
            neighbor = nodes_by_id.get(neighbor_id)
            if busbar_id in busbar_ids and neighbor is not None:
                if neighbor.kind == "connectivity_node":
                    backbone_junction_ids.add(neighbor_id)

    backbone_ids = busbar_ids | backbone_junction_ids
    backbone_components = _connected_components(
        backbone_ids, room_group.internal_edges
    )
    bus_component_records: list[tuple[str, tuple[str, ...]]] = []
    backbone_bus_group: dict[str, str] = {}
    for component in backbone_components:
        physical_busbars = sorted(set(component) & busbar_ids)
        if not physical_busbars:
            continue
        bus_group_id = (
            f"derived:bus_group:{room_group.room_id}:{physical_busbars[0]}"
        )
        bus_component_records.append((bus_group_id, component))
        for node_id in component:
            backbone_bus_group[node_id] = bus_group_id

    non_backbone_ids = set(nodes_by_id) - backbone_ids
    bay_groups: list[BayGroup] = []
    unassigned_member_ids: set[str] = set()
    member_bay: dict[str, str] = {}
    for component in _connected_components(
        non_backbone_ids, room_group.internal_edges
    ):
        component_ids = set(component)
        bus_connection_edges = tuple(
            sorted(
                (
                    edge
                    for edge in room_group.internal_edges
                    if (
                        edge.source in component_ids
                        and edge.target in backbone_ids
                    )
                    or (
                        edge.target in component_ids
                        and edge.source in backbone_ids
                    )
                ),
                key=lambda edge: edge.edge_id,
            )
        )
        if not bus_connection_edges:
            unassigned_member_ids.update(component_ids)
            continue

        attachment_ids = {
            edge.target if edge.source in component_ids else edge.source
            for edge in bus_connection_edges
        }
        bus_group_ids = tuple(
            sorted({backbone_bus_group[node_id] for node_id in attachment_ids})
        )
        boundary_ports = tuple(
            sorted(
                (
                    port
                    for port in room_group.boundary_ports
                    if port.internal_node_id in component_ids
                ),
                key=lambda port: port.port_id,
            )
        )
        members = tuple(nodes_by_id[node_id] for node_id in component)
        role, classification_basis = _bay_role(
            members,
            bus_group_count=len(bus_group_ids),
            boundary_port_count=len(boundary_ports),
        )
        bay_id = f"derived:bay_group:{room_group.room_id}:{component[0]}"
        bay_groups.append(
            BayGroup(
                bay_id=bay_id,
                parent_room_id=room_group.room_id,
                role=role,
                bus_group_ids=bus_group_ids,
                bus_attachment_node_ids=tuple(sorted(attachment_ids)),
                members=members,
                internal_edges=tuple(
                    sorted(
                        (
                            edge
                            for edge in room_group.internal_edges
                            if edge.source in component_ids
                            and edge.target in component_ids
                        ),
                        key=lambda edge: edge.edge_id,
                    )
                ),
                bus_connection_edges=bus_connection_edges,
                boundary_ports=boundary_ports,
                classification_basis=classification_basis,
            )
        )
        for node_id in component:
            member_bay[node_id] = bay_id

    bay_groups.sort(key=lambda group: group.bay_id)
    bay_ids_by_bus: dict[str, list[str]] = {
        record[0]: [] for record in bus_component_records
    }
    for bay_group in bay_groups:
        for bus_group_id in bay_group.bus_group_ids:
            bay_ids_by_bus[bus_group_id].append(bay_group.bay_id)

    direct_ports_by_bus: dict[str, list[BoundaryPort]] = {
        record[0]: [] for record in bus_component_records
    }
    unassigned_boundary_port_ids: set[str] = set()
    for port in room_group.boundary_ports:
        bus_group_id = backbone_bus_group.get(port.internal_node_id)
        if bus_group_id is not None:
            direct_ports_by_bus[bus_group_id].append(port)
        elif port.internal_node_id not in member_bay:
            unassigned_boundary_port_ids.add(port.port_id)

    bus_groups: list[BusGroup] = []
    for bus_group_id, component in sorted(bus_component_records):
        component_ids = set(component)
        bus_groups.append(
            BusGroup(
                bus_group_id=bus_group_id,
                parent_room_id=room_group.room_id,
                busbar_nodes=tuple(
                    nodes_by_id[node_id]
                    for node_id in sorted(component_ids & busbar_ids)
                ),
                backbone_junction_nodes=tuple(
                    nodes_by_id[node_id]
                    for node_id in sorted(component_ids & backbone_junction_ids)
                ),
                backbone_edges=tuple(
                    sorted(
                        (
                            edge
                            for edge in room_group.internal_edges
                            if edge.source in component_ids
                            and edge.target in component_ids
                        ),
                        key=lambda edge: edge.edge_id,
                    )
                ),
                bay_ids=tuple(sorted(bay_ids_by_bus[bus_group_id])),
                direct_boundary_ports=tuple(
                    sorted(
                        direct_ports_by_bus[bus_group_id],
                        key=lambda port: port.port_id,
                    )
                ),
            )
        )

    return replace(
        room_group,
        bus_groups=tuple(bus_groups),
        bay_groups=tuple(bay_groups),
        unassigned_member_node_ids=tuple(sorted(unassigned_member_ids)),
        unassigned_boundary_port_ids=tuple(
            sorted(unassigned_boundary_port_ids)
        ),
    )


def build_room_groups(
    display_graph: DisplayGraph,
    *,
    resolution: RoomMembershipResolution | None = None,
) -> tuple[RoomGroup, ...]:
    """Derive room-local subgraphs without changing display connectivity.

    SQL room ownership is the authoritative seed.  The model projection may
    then add (1) a connectivity node adjacent to exactly one SQL-owned room
    and (2) a roomless equipment leaf whose complete set of evidence-backed
    junction spokes terminates at connectivity nodes already assigned to one
    room.  The second step deliberately does not recurse back into more
    junctions, preventing a room assignment from leaking along a feeder.

    """

    nodes_by_id = {node.node_id: node for node in display_graph.nodes}
    room_resolution = resolution or resolve_room_memberships(
        display_graph.nodes, display_graph.edges
    )
    node_room = {
        node_id: room_id
        for node_id, room_id in room_resolution.room_by_node.items()
        if room_resolution.evidence_by_node[node_id].source != "boundary_context"
    }
    explicit_by_room: dict[str, set[str]] = {}
    derived_by_room: dict[str, set[str]] = {}
    derived_equipment_by_room: dict[str, set[str]] = {}
    for node in display_graph.nodes:
        room_id = node_room.get(node.node_id)
        if room_id is None:
            continue
        source = room_resolution.evidence_by_node[node.node_id].source
        if source == "sql_room_id":
            explicit_by_room.setdefault(room_id, set()).add(node.node_id)
        elif source == "topology_neighbor_consensus":
            derived_by_room.setdefault(room_id, set()).add(node.node_id)
        elif source == "bounded_model_topology":
            derived_equipment_by_room.setdefault(room_id, set()).add(node.node_id)

    members_by_room: dict[str, set[str]] = {
        room_id: set(member_ids)
        for room_id, member_ids in explicit_by_room.items()
    }
    for room_id, member_ids in derived_by_room.items():
        members_by_room.setdefault(room_id, set()).update(member_ids)
    for room_id, member_ids in derived_equipment_by_room.items():
        members_by_room.setdefault(room_id, set()).update(member_ids)

    internal_by_room: dict[str, list[DiagramEdge]] = {
        room_id: [] for room_id in members_by_room
    }
    ports_by_room: dict[str, list[BoundaryPort]] = {
        room_id: [] for room_id in members_by_room
    }
    for edge in display_graph.edges:
        source_room = node_room.get(edge.source)
        target_room = node_room.get(edge.target)
        if source_room is not None and source_room == target_room:
            internal_by_room[source_room].append(edge)
            continue
        for room_id, internal_id, external_id in (
            (source_room, edge.source, edge.target),
            (target_room, edge.target, edge.source),
        ):
            if room_id is None:
                continue
            connectivity = edge.attributes.get("connectivity_node_key")
            if connectivity in (None, ""):
                connectivity_keys = tuple(
                    str(value)
                    for value in edge.attributes.get(
                        "connectivity_node_keys", ()
                    )
                    if value not in (None, "")
                )
                internal_node = nodes_by_id.get(internal_id)
                if (
                    internal_node is not None
                    and internal_node.kind == "connectivity_node"
                ):
                    connectivity = internal_id
                elif len(connectivity_keys) == 1:
                    connectivity = connectivity_keys[0]
            ports_by_room[room_id].append(
                BoundaryPort(
                    port_id=(
                        f"derived:room_boundary_port:{room_id}:"
                        f"{edge.edge_id}:{internal_id}"
                    ),
                    room_id=room_id,
                    internal_node_id=internal_id,
                    external_node_id=external_id,
                    display_edge_id=edge.edge_id,
                    connectivity_node_key=(
                        str(connectivity) if connectivity not in (None, "") else None
                    ),
                    evidence_edge_ids=edge.evidence_edge_ids,
                    source_row_ids=edge.source_row_ids,
                )
            )

    groups: list[RoomGroup] = []
    for room_id in sorted(members_by_room):
        member_ids = members_by_room[room_id]
        groups.append(
            build_bus_bay_groups(
                RoomGroup(
                    room_id=room_id,
                    members=tuple(
                        nodes_by_id[node_id] for node_id in sorted(member_ids)
                    ),
                    internal_edges=tuple(
                        sorted(
                            internal_by_room[room_id], key=lambda edge: edge.edge_id
                        )
                    ),
                    boundary_ports=tuple(
                        sorted(
                            ports_by_room[room_id], key=lambda port: port.port_id
                        )
                    ),
                    explicit_member_node_ids=tuple(
                        sorted(explicit_by_room.get(room_id, ()))
                    ),
                    derived_junction_node_ids=tuple(
                        sorted(derived_by_room.get(room_id, ()))
                    ),
                    derived_equipment_node_ids=tuple(
                        sorted(derived_equipment_by_room.get(room_id, ()))
                    ),
                    membership_basis=(
                        "canonical_model_room_membership_resolution"
                    ),
                )
            )
        )
    return tuple(groups)


@dataclass(frozen=True, order=True)
class SvgGraphicalRelation:
    """One raw-SVG graphical relation kept separate from physical topology.

    These relations are auxiliary drawing evidence only.  They must never be
    promoted to SQL-backed terminal incidence edges or used as an electrical
    connectivity claim.
    """

    source_raw_id: str
    target_raw_id: str
    source_file: str
    branch_raw_id: str
    path_raw_ids: tuple[str, ...]
    branch_target_count: int

    def __post_init__(self) -> None:
        if not self.source_raw_id or not self.target_raw_id or not self.source_file:
            raise ValueError("SVG graphical relations require source evidence")
        if self.branch_target_count < 1:
            raise ValueError("SVG graphical relation target count must be positive")
        object.__setattr__(self, "path_raw_ids", tuple(self.path_raw_ids))


@dataclass(frozen=True)
class DiagramSpec:
    kind: str
    diagram_id: str
    title: str
    description: str
    dataset_fingerprint: str
    public_api_version: str
    context_version: str
    schema_contract_version: str
    nodes: tuple[DiagramNode, ...]
    edges: tuple[DiagramEdge, ...]
    diagnostics: tuple[Diagnostic, ...] = ()
    roots: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)
    schema_version: str = DIAGRAM_SCHEMA_VERSION
    layout_kind: str = "deterministic_topological"

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        object.__setattr__(self, "roots", tuple(self.roots))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError(f"{self.kind} contains duplicate diagram node IDs")
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError(f"{self.kind} contains duplicate diagram edge IDs")
        known = set(node_ids)
        if any(edge.source not in known or edge.target not in known for edge in self.edges):
            raise ValueError(f"{self.kind} contains an edge with a missing endpoint")
        if any(root not in known for root in self.roots):
            raise ValueError(f"{self.kind} contains an unknown layout root")


def _state_attributes(
    node: TopologyNode,
    states: Mapping[NodeKey, EquipmentOperatingState],
) -> dict[str, object]:
    state = states.get(node.key)
    if state is None:
        return {}
    return {
        "operating_state": state.state.value,
        "operating_basis": state.basis.value,
        "state_assumed": state.assumed,
        "observation_time": state.observation_time,
        "state_source_row_ids": state.source_row_ids,
    }


_PLACEHOLDER_LABEL_BY_TYPE: Mapping[str, str] = {
    "1702": "馈线段",
    "1710": "母线",
    "1714": "杆塔",
}


def _normalized_display_label(node: TopologyNode) -> tuple[str, str]:
    source_label = node.name or node.key.raw_id
    base = _PLACEHOLDER_LABEL_BY_TYPE.get(node.equipment_type_code)
    if base and source_label.strip().casefold() == f"{base}XX".casefold():
        return base, source_label
    return source_label, source_label


def _from_topology_node(
    node: TopologyNode,
    states: Mapping[NodeKey, EquipmentOperatingState] | None = None,
) -> DiagramNode:
    label, source_label = _normalized_display_label(node)
    attributes: dict[str, object] = {
        "voltage_type_code": node.voltage_type_code,
        "room_id": node.room_id,
        "equipment_type_code": node.equipment_type_code,
        "equipment_type_name": node.equipment_type_name,
        "topology_semantics": "physical_incidence_node",
    }
    if node.composite_switch_id:
        attributes["composite_switch_id"] = (
            f"{node.key.scope.value}:equipment:{node.composite_switch_id}"
        )
    if node.composite_member_ids:
        attributes["composite_member_ids"] = tuple(
            f"{node.key.scope.value}:equipment:{raw_id}" for raw_id in node.composite_member_ids
        )
    if label != source_label:
        attributes.update(
            {
                "source_label": source_label,
                "label_normalization": "remove_dataset_placeholder_suffix_xx",
            }
        )
    if states:
        attributes.update(_state_attributes(node, states))
    return DiagramNode(
        node_id=node.key.stable_id,
        raw_id=node.key.raw_id,
        kind=node.key.kind.value,
        scope=node.key.scope.value,
        label=label,
        symbol_key=node.equipment_type_code or node.key.kind.value,
        feeder_id=node.feeder_id,
        station_id=node.station_id,
        source_row_ids=node.source_row_ids,
        attributes=attributes,
    )


def _from_topology_edge(edge: TopologyEdge) -> DiagramEdge:
    return DiagramEdge(
        edge_id=edge.edge_id,
        source=edge.source.stable_id,
        target=edge.target.stable_id,
        kind=edge.kind.value,
        physical=True,
        source_row_ids=edge.source_row_ids,
        evidence_edge_ids=(edge.edge_id,),
        attributes={"topology_semantics": "physical_incidence"},
    )


def _stable_diagnostics(values: Iterable[Diagnostic]) -> tuple[Diagnostic, ...]:
    unique: dict[tuple[object, ...], Diagnostic] = {}
    for item in values:
        key = (
            item.code,
            item.severity.value,
            item.subject,
            item.message,
            item.source_row_ids,
            item.raw_target_id,
            tuple(candidate.stable_id for candidate in item.candidate_node_keys),
        )
        unique[key] = item
    return tuple(
        unique[key]
        for key in sorted(
            unique,
            key=lambda value: tuple("" if part is None else str(part) for part in value),
        )
    )


def _base(topology: IncidenceTopology) -> dict[str, str]:
    return {
        "dataset_fingerprint": topology.dataset_fingerprint,
        "public_api_version": topology.public_api_version,
        "context_version": topology.context_version,
        "schema_contract_version": topology.schema_contract_version,
    }


def build_single_line_diagram(
    topology: IncidenceTopology,
    snapshot: OperatingSnapshot,
    feeder: ResolvedFeeder,
    *,
    diagnostics: Iterable[Diagnostic] = (),
) -> DiagramSpec:
    """Build one feeder's auditable device-terminal-connectivity view."""

    seeds = {
        node.key
        for node in topology.nodes
        if node.feeder_id == feeder.raw_id
        and node.key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END}
    }
    selected = set(seeds)
    first_edges = [
        edge for edge in topology.edges if edge.source in seeds or edge.target in seeds
    ]
    terminal_evidenced_seeds = {
        key
        for edge in first_edges
        if edge.kind
        in {
            TopologyEdgeKind.EQUIPMENT_TERMINAL,
            TopologyEdgeKind.LINE_END_TERMINAL,
        }
        for key in (edge.source, edge.target)
        if key in seeds
    }
    feeder_body_without_terminal = tuple(
        sorted(seeds - terminal_evidenced_seeds)
    )
    for edge in first_edges:
        selected.update((edge.source, edge.target))
    terminals = {key for key in selected if key.kind is NodeKind.TERMINAL}
    second_edges = [
        edge
        for edge in topology.edges
        if edge.source in terminals or edge.target in terminals
    ]
    for edge in second_edges:
        selected.update((edge.source, edge.target))

    # Preserve one physical hop beyond the feeder body as an explicit
    # boundary stub.  This reveals source-side and tie-side owners connected
    # to an already selected connectivity node without recursively exploding
    # a station bus into the entire network.
    selected_connectivity = {
        key for key in selected if key.kind is NodeKind.CONNECTIVITY_NODE
    }
    boundary_terminal_edges = [
        edge
        for edge in topology.edges
        if edge.source in selected_connectivity or edge.target in selected_connectivity
    ]
    boundary_terminals = {
        key
        for edge in boundary_terminal_edges
        for key in (edge.source, edge.target)
        if key.kind is NodeKind.TERMINAL
    }
    boundary_owner_edges = [
        edge
        for edge in topology.edges
        if edge.source in boundary_terminals or edge.target in boundary_terminals
    ]
    for edge in (*boundary_terminal_edges, *boundary_owner_edges):
        selected.update((edge.source, edge.target))
    boundary_owner_keys = {
        key
        for key in selected
        if key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END} and key not in seeds
    }

    node_by_key = topology.nodes_by_key
    states_by_key = snapshot.states_by_key
    orphan_equipment_keys = tuple(sorted(feeder_body_without_terminal))
    selected_labels = Counter(
        _normalized_display_label(node_by_key[key])[0].strip().casefold()
        for key in selected
        if key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END}
    )
    node_values: list[DiagramNode] = []
    for key in sorted(selected):
        value = _from_topology_node(node_by_key[key], states_by_key)
        attributes = dict(value.attributes)
        if (
            key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END}
            and selected_labels[value.label.strip().casefold()] > 1
        ):
            attributes.update(
                {
                    "display_label": f"{value.label} · {value.raw_id}",
                    "display_label_reason": "non_unique_equipment_name",
                }
            )
        if key in seeds:
            attributes["view_role"] = "feeder_body"
        elif key in boundary_owner_keys:
            attributes.update(
                {
                    "view_role": "boundary_stub",
                    "boundary_reason": "one_hop_across_selected_connectivity_node",
                }
            )
        else:
            attributes["view_role"] = "incidence_context"
        node_values.append(
            DiagramNode(
                node_id=value.node_id,
                raw_id=value.raw_id,
                kind=value.kind,
                scope=value.scope,
                label=value.label,
                symbol_key=value.symbol_key,
                feeder_id=value.feeder_id,
                station_id=value.station_id,
                source_row_ids=value.source_row_ids,
                attributes=attributes,
            )
        )
    nodes = tuple(node_values)
    physical_edges = tuple(
        _from_topology_edge(edge)
        for edge in sorted(topology.edges, key=lambda item: item.edge_id)
        if edge.source in selected and edge.target in selected
    )
    edges = physical_edges
    local_degree: dict[str, int] = {node.node_id: 0 for node in nodes}
    for edge in edges:
        local_degree[edge.source] += 1
        local_degree[edge.target] += 1
    neighbors: dict[NodeKey, set[NodeKey]] = {}
    key_by_stable_id = {key.stable_id: key for key in selected}
    for edge in edges:
        source_key = key_by_stable_id[edge.source]
        target_key = key_by_stable_id[edge.target]
        neighbors.setdefault(source_key, set()).add(target_key)
        neighbors.setdefault(target_key, set()).add(source_key)
    source_anchor_keys = tuple(
        sorted(
            key
            for key in selected_connectivity
            if {
                neighbor.scope
                for neighbor in neighbors.get(key, ())
                if neighbor.kind is NodeKind.TERMINAL
            }
            >= {NodeScope.DISTRIBUTION, NodeScope.TRANSMISSION}
        )
    )
    roots = tuple(key.stable_id for key in source_anchor_keys)
    if not roots:
        roots = tuple(
            sorted(
                node.node_id
                for node in nodes
                if local_degree[node.node_id] <= 1
                and node.kind in {NodeKind.LINE_END.value, NodeKind.EQUIPMENT.value}
            )[:1]
        )
    local_diagnostics = list(diagnostics)
    if not seeds:
        local_diagnostics.append(
            Diagnostic(
                code="feeder_has_no_topology_nodes",
                severity=DiagnosticSeverity.WARNING,
                subject=feeder.raw_id,
                message="The selected feeder has no catalog-backed physical topology nodes.",
                source_row_ids=feeder.source_row_ids,
            )
        )
    if feeder_body_without_terminal:
        local_diagnostics.append(
            Diagnostic(
                code="FEEDER_BODY_WITHOUT_TERMINAL_EVIDENCE",
                severity=DiagnosticSeverity.WARNING,
                subject=feeder.raw_id,
                message=(
                    f"{len(feeder_body_without_terminal)} feeder-body equipment or "
                    "line-end nodes have no catalog-backed terminal incidence edge."
                ),
                source_row_ids=tuple(
                    sorted(
                        {
                            row_id
                            for key in feeder_body_without_terminal
                            for row_id in node_by_key[key].source_row_ids
                        }
                    )
                ),
                candidate_node_keys=feeder_body_without_terminal,
            )
        )
    if orphan_equipment_keys:
        local_diagnostics.append(
            Diagnostic(
                code="SQL_TERMINAL_EVIDENCE_UNAVAILABLE",
                severity=DiagnosticSeverity.WARNING,
                subject=feeder.raw_id,
                message=(
                    f"{len(orphan_equipment_keys)} feeder-body equipment or line-end "
                    "nodes have no SQL terminal incidence evidence; no display "
                    "connection was inferred or fabricated."
                ),
                source_row_ids=tuple(
                    sorted(
                        {
                            row_id
                            for key in orphan_equipment_keys
                            for row_id in node_by_key[key].source_row_ids
                        }
                    )
                ),
                candidate_node_keys=orphan_equipment_keys,
            )
        )
    return DiagramSpec(
        kind="single_line",
        diagram_id=f"single_line:{feeder.raw_id}",
        title=f"馈线单线图：{feeder.name or feeder.raw_id}",
        description=(
            "由结构化模型的设备—端子—连接点关系自动排版；坐标仅为"
            "deterministic_topological 布局，不代表地理位置。"
        ),
        nodes=nodes,
        edges=edges,
        diagnostics=_stable_diagnostics(local_diagnostics),
        roots=roots,
        metadata={
            "feeder_id": feeder.raw_id,
            "feeder_name": feeder.name,
            "selector": feeder.selector,
            "selector_matched_by": feeder.matched_by.value,
            "start_station_id": feeder.start_station_id,
            "boundary_stub_count": len(boundary_owner_keys),
            "feeder_body_without_terminal_count": len(
                feeder_body_without_terminal
            ),
            "sql_orphan_equipment_count": len(orphan_equipment_keys),
            "sql_orphan_equipment_raw_ids": tuple(
                key.raw_id for key in orphan_equipment_keys
            ),
            "generation_semantic_source": "project_context_model_only",
            "target_svg_semantic_inputs_used": False,
            "source_anchor_count": len(source_anchor_keys),
            "physical_edge_kinds": tuple(
                sorted({edge.kind for edge in edges if edge.physical})
            ),
            "coordinate_semantics": "non_geographical",
        },
        **_base(topology),
    )


def _external_boundary_display_node(node: DiagramNode) -> DiagramNode:
    """Render a cross-feeder owner with the strongest available context.

    A boundary owner that has an authoritative SQL room must remain inside
    that room: replacing it with a generic endpoint loses the station identity
    that explains where the feeder actually enters the neighbouring feeder.
    Owners without a room remain explicit ungrouped boundary endpoints.
    """

    if node.attributes.get("view_role") != "boundary_stub":
        return node
    if node.attributes.get("room_id"):
        attributes = dict(node.attributes)
        attributes.update(
            {
                "display_role": "cross_feeder_station_context",
                "boundary_context": "sql_room_id_preserved",
                "boundary_original_kind": node.kind,
                "boundary_original_symbol_key": node.symbol_key,
                "boundary_feeder_id": node.feeder_id,
                "source_label": node.attributes.get("source_label") or node.label,
            }
        )
        return replace(node, attributes=attributes)
    attributes = {
        key: value
        for key, value in node.attributes.items()
        if key not in {"room_id", "visual_room_id", "visual_room_source"}
    }
    attributes.update(
        {
            "display_label": "外部馈线边界",
            "display_role": "external_feeder_boundary",
            "source_label": node.attributes.get("source_label") or node.label,
            "boundary_original_kind": node.kind,
            "boundary_original_symbol_key": node.symbol_key,
            "boundary_feeder_id": node.feeder_id,
        }
    )
    return replace(
        node,
        kind="line_end",
        symbol_key="line_end",
        attributes=attributes,
    )


def _tuple_attribute_values(
    attributes: Mapping[str, object], key: str
) -> tuple[object, ...]:
    value = attributes.get(key, ())
    if isinstance(value, str):
        return (value,)
    try:
        return tuple(value)  # type: ignore[arg-type]
    except TypeError:
        return ()


def _supply_trace_display_backup_path_indexes(
    spec: DiagramSpec, *, backup_display_policy: str
) -> frozenset[int]:
    if backup_display_policy not in {"all", "one_representative_per_source_bus"}:
        raise ValueError(f"unsupported backup display policy {backup_display_policy!r}")
    records = [
        item for item in spec.metadata.get("backup_paths", ())
        if isinstance(item, Mapping) and item.get("path_index") is not None
    ]
    if backup_display_policy == "all":
        return frozenset(int(item["path_index"]) for item in records)
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for item in records:
        bus = item.get("source_bus_key")
        if bus is not None:
            grouped.setdefault(str(bus), []).append(item)
    return frozenset(
        int(min(items, key=lambda item: (int(item.get("hop_count", 10**12)), int(item["path_index"]))) ["path_index"])
        for items in grouped.values()
    )


def _supply_trace_display_subset(
    spec: DiagramSpec, *, backup_display_policy: str
) -> DiagramSpec:
    if backup_display_policy == "all":
        return replace(spec, kind="single_line")
    selected = _supply_trace_display_backup_path_indexes(
        spec, backup_display_policy=backup_display_policy
    )
    backup_records = [
        item for item in spec.metadata.get("backup_paths", ())
        if isinstance(item, Mapping) and item.get("path_index") is not None
        and int(item["path_index"]) in selected
    ]
    backup_nodes = {str(value) for item in backup_records for value in item.get("node_keys", ())}
    backup_edges = {str(value) for item in backup_records for value in item.get("edge_ids", ())}
    current_nodes = {
        node.node_id for node in spec.nodes
        if node.attributes.get("complete_current_corridor")
        or node.attributes.get("trace_role") in {"target", "source_anchor", "source_bus", "path"}
    }
    current_edges = {
        edge.edge_id for edge in spec.edges
        if edge.attributes.get("complete_current_corridor")
        or _tuple_attribute_values(edge.attributes, "trace_path_indexes")
    }
    edge_ids = current_edges | backup_edges
    physical = tuple(edge for edge in spec.edges if edge.physical and edge.edge_id in edge_ids)
    node_ids = current_nodes | backup_nodes
    node_ids.update(endpoint for edge in physical for endpoint in (edge.source, edge.target))
    nodes = tuple(node for node in spec.nodes if node.node_id in node_ids)
    known = {node.node_id for node in nodes}
    edges = tuple(
        edge for edge in spec.edges
        if edge.source in known and edge.target in known
        and ((edge.physical and edge.edge_id in edge_ids) or not edge.physical)
    )
    return replace(spec, kind="single_line", nodes=nodes, edges=edges)


def build_supply_trace_display_projection(
    spec: DiagramSpec, *, backup_display_policy: str = "all"
) -> tuple[tuple[DiagramNode, ...], tuple[DiagramEdge, ...]]:
    """Return the single_line display projection for a supply_trace trace spec."""
    if spec.kind != "supply_trace":
        return spec.nodes, spec.edges
    projected = build_single_line_display_projection(
        _supply_trace_display_subset(spec, backup_display_policy=backup_display_policy)
    )
    return projected.nodes, projected.edges


@dataclass
class _ProjectionLink:
    """Mutable topology-preserving link used only while building an SVG view."""

    source: str
    target: str
    evidence_edge_ids: set[str] = field(default_factory=set)
    connectivity_node_keys: set[str] = field(default_factory=set)
    endpoint_terminal_ids: dict[str, set[str]] = field(default_factory=dict)
    source_line_segment_key: str | None = None


def build_single_line_display_projection(
    spec: DiagramSpec,
) -> DisplayGraph:
    """Project incidence while preserving every auditable feeder-segment PSR.

    SQL terminals remain implementation-level attachment records.  A type-1702
    feeder segment becomes exactly one display edge when it has two
    catalog-backed terminals and two distinct connectivity nodes.  Endpoint
    connectivity nodes may project onto their sole visible equipment owner, but
    consecutive feeder segments are never merged: their shared connectivity
    node remains visible so each source PSR retains an independent SVG object.
    Every derived edge retains its physical evidence, source segment identity,
    and connectivity-node IDs, so the projection is reversible against SQL JSON.
    """

    if spec.kind != "single_line":
        return DisplayGraph(
            projection_kind="identity",
            source_diagram_id=spec.diagram_id,
            nodes=spec.nodes,
            edges=spec.edges,
            roots=spec.roots,
            metadata={"source_diagram_kind": spec.kind},
        )

    nodes_by_id = {node.node_id: node for node in spec.nodes}
    equipment_kinds = {"equipment", "line_end"}
    physical_edges = [edge for edge in spec.edges if edge.physical]

    terminal_owner: dict[str, str] = {}
    terminal_connectivity: dict[str, str] = {}
    terminal_connectivities: dict[str, set[str]] = {}
    connectivity_terminals: dict[str, set[str]] = {}
    for edge in physical_edges:
        source = nodes_by_id.get(edge.source)
        target = nodes_by_id.get(edge.target)
        if source is None or target is None:
            continue
        if edge.kind in {"equipment_terminal", "line_end_terminal"}:
            owner = edge.source if source.kind in equipment_kinds else edge.target
            terminal = edge.target if owner == edge.source else edge.source
            terminal_owner[terminal] = owner
        elif edge.kind == "terminal_connectivity_node":
            terminal = edge.source if source.kind == "terminal" else edge.target
            connectivity = edge.target if terminal == edge.source else edge.source
            terminal_connectivity[terminal] = connectivity
            terminal_connectivities.setdefault(terminal, set()).add(connectivity)
            connectivity_terminals.setdefault(connectivity, set()).add(terminal)

    owner_terminals: dict[str, set[str]] = {}
    owner_connectivities: dict[str, set[str]] = {}
    owner_connectivity_evidence: dict[tuple[str, str], set[str]] = {}
    owner_connectivity_terminals: dict[tuple[str, str], set[str]] = {}
    terminal_evidence: dict[str, set[str]] = {}
    for edge in physical_edges:
        for endpoint in (edge.source, edge.target):
            if nodes_by_id.get(endpoint) is not None and nodes_by_id[endpoint].kind == "terminal":
                terminal_evidence.setdefault(endpoint, set()).add(edge.edge_id)

    connectivity_equipment: dict[str, set[str]] = {}
    for terminal, connectivity in terminal_connectivity.items():
        owner = terminal_owner.get(terminal)
        if owner is None:
            continue
        connectivity_equipment.setdefault(connectivity, set()).add(owner)
        owner_terminals.setdefault(owner, set()).add(terminal)
        owner_connectivities.setdefault(owner, set()).add(connectivity)
        owner_connectivity_terminals.setdefault((owner, connectivity), set()).add(
            terminal
        )
        owner_connectivity_evidence.setdefault((owner, connectivity), set()).update(
            terminal_evidence.get(terminal, ())
        )

    equipment_ids = {
        node.node_id for node in spec.nodes if node.kind in equipment_kinds
    }
    feeder_segments = {
        node_id
        for node_id in equipment_ids
        if nodes_by_id[node_id].symbol_key == "1702"
    }
    buses = {
        node_id
        for node_id in equipment_ids
        if nodes_by_id[node_id].symbol_key == "1710"
    }

    projected_segments = {
        node_id
        for node_id in feeder_segments
        if len(owner_terminals.get(node_id, ())) == 2
        and all(
            terminal in terminal_connectivity
            for terminal in owner_terminals.get(node_id, ())
        )
        and len(owner_connectivities.get(node_id, ())) == 2
    }

    absorbed_leaf_links: set[tuple[str, str]] = set()
    absorbed_terminal_endpoints: list[dict[str, object]] = []
    for equipment_id in sorted(equipment_ids):
        equipment = nodes_by_id[equipment_id]
        if equipment.symbol_key != DISTRIBUTION_TRANSFORMER_TYPE_CODE:
            continue
        terminals = tuple(
            sorted(
                terminal
                for terminal, owner in terminal_owner.items()
                if owner == equipment_id
            )
        )
        if len(terminals) != 2 or any(
            len(terminal_connectivities.get(terminal, ())) != 1
            for terminal in terminals
        ):
            continue
        terminal_by_connectivity = {
            next(iter(terminal_connectivities[terminal])): terminal
            for terminal in terminals
        }
        if len(terminal_by_connectivity) != 2:
            continue
        leaf_connectivities = tuple(
            connectivity
            for connectivity in sorted(terminal_by_connectivity)
            if connectivity_equipment.get(connectivity, set()) == {equipment_id}
            and connectivity_terminals.get(connectivity, set())
            == {terminal_by_connectivity[connectivity]}
        )
        if len(leaf_connectivities) != 1:
            continue
        leaf_connectivity = leaf_connectivities[0]
        network_connectivities = set(terminal_by_connectivity) - {
            leaf_connectivity
        }
        if len(network_connectivities) != 1 or len(
            connectivity_equipment.get(next(iter(network_connectivities)), ())
        ) < 2:
            continue
        terminal_id = terminal_by_connectivity[leaf_connectivity]
        absorbed_leaf_links.add((equipment_id, leaf_connectivity))
        absorbed_terminal_endpoints.append(
            {
                "equipment_id": equipment_id,
                "equipment_raw_id": equipment.raw_id,
                "terminal_id": terminal_id,
                "terminal_raw_id": nodes_by_id[terminal_id].raw_id,
                "connectivity_node_id": leaf_connectivity,
                "connectivity_node_raw_id": nodes_by_id[leaf_connectivity].raw_id,
                "evidence_edge_ids": tuple(
                    sorted(
                        owner_connectivity_evidence.get(
                            (equipment_id, leaf_connectivity), ()
                        )
                    )
                ),
                "reason": "TRANSFORMER_EXCLUSIVE_LEAF_ABSORBED",
            }
        )
    ordered_absorbed_terminal_endpoints = tuple(
        sorted(
            absorbed_terminal_endpoints,
            key=lambda endpoint: (
                str(endpoint["equipment_id"]),
                str(endpoint["terminal_id"]),
                str(endpoint["connectivity_node_id"]),
            ),
        )
    )

    representatives: dict[str, str] = {}
    for connectivity, owners in connectivity_equipment.items():
        bus_owners = tuple(sorted(owners & buses))
        visible_owners = tuple(sorted(owners - projected_segments))
        if len(owners) == 2 and len(visible_owners) == 1:
            representatives[connectivity] = visible_owners[0]
        elif len(bus_owners) == 1 and len(visible_owners) <= 2:
            representatives[connectivity] = bus_owners[0]
        else:
            representatives[connectivity] = connectivity

    # A segment whose endpoints project to the same anchor is not a safe
    # contraction: retaining it exposes a loop or duplicate-terminal anomaly.
    projected_segments = {
        node_id
        for node_id in projected_segments
        if len(
            {
                representatives[connectivity]
                for connectivity in owner_connectivities[node_id]
            }
        )
        == 2
    }
    incomplete_segments = feeder_segments - projected_segments

    def _display_projection_node(node: DiagramNode) -> DiagramNode:
        display_node = _external_boundary_display_node(node)
        if node.node_id not in incomplete_segments:
            return display_node
        terminals = tuple(sorted(owner_terminals.get(node.node_id, ())))
        connectivities = tuple(sorted(owner_connectivities.get(node.node_id, ())))
        if len(terminals) != 2:
            reason = "LINE_SEGMENT_TERMINAL_COUNT_NOT_TWO"
        elif any(terminal not in terminal_connectivity for terminal in terminals):
            reason = "LINE_SEGMENT_TERMINAL_CONNECTIVITY_INCOMPLETE"
        elif len(connectivities) != 2:
            reason = "LINE_SEGMENT_CONNECTIVITY_NODE_COUNT_NOT_TWO"
        else:
            reason = "LINE_SEGMENT_ENDPOINTS_COLLAPSE_TO_ONE_DISPLAY_ANCHOR"
        return replace(
            display_node,
            attributes={
                **display_node.attributes,
                "line_segment_projection_status": "incomplete",
                "line_segment_projection_reason": reason,
                "line_segment_terminal_count": len(terminals),
                "line_segment_connectivity_node_count": len(connectivities),
            },
        )

    links: list[_ProjectionLink] = []
    for connectivity, owners in sorted(connectivity_equipment.items()):
        representative = representatives[connectivity]
        visible_owners = owners - projected_segments
        for owner in sorted(visible_owners - {representative}):
            if (owner, connectivity) in absorbed_leaf_links:
                continue
            evidence = set(
                owner_connectivity_evidence.get((owner, connectivity), ())
            )
            if representative != connectivity:
                evidence.update(
                    owner_connectivity_evidence.get(
                        (representative, connectivity), ()
                    )
                )
            endpoint_terminal_ids = {
                owner: set(
                    owner_connectivity_terminals.get((owner, connectivity), ())
                )
            }
            if representative != connectivity:
                endpoint_terminal_ids[representative] = set(
                    owner_connectivity_terminals.get(
                        (representative, connectivity), ()
                    )
                )
            links.append(
                _ProjectionLink(
                    representative,
                    owner,
                    evidence_edge_ids=evidence,
                    connectivity_node_keys={connectivity},
                    endpoint_terminal_ids=endpoint_terminal_ids,
                )
            )

    for segment in sorted(projected_segments):
        connectivities = tuple(sorted(owner_connectivities[segment]))
        source = representatives[connectivities[0]]
        target = representatives[connectivities[1]]
        evidence: set[str] = set()
        endpoint_terminal_ids: dict[str, set[str]] = {}
        for connectivity in connectivities:
            evidence.update(
                owner_connectivity_evidence.get((segment, connectivity), ())
            )
            representative = representatives[connectivity]
            if representative != connectivity:
                evidence.update(
                    owner_connectivity_evidence.get(
                        (representative, connectivity), ()
                    )
                )
                endpoint_terminal_ids.setdefault(representative, set()).update(
                    owner_connectivity_terminals.get(
                        (representative, connectivity), ()
                    )
                )
        links.append(
            _ProjectionLink(
                source,
                target,
                evidence_edge_ids=evidence,
                connectivity_node_keys=set(connectivities),
                endpoint_terminal_ids=endpoint_terminal_ids,
                source_line_segment_key=segment,
            )
        )

    # Merge exact duplicates only; parallel paths with different evidence remain
    # distinct and therefore auditable.
    deduplicated: dict[
        tuple[tuple[str, str], tuple[str, ...], str | None],
        _ProjectionLink,
    ] = {}
    for link in links:
        endpoints = tuple(sorted((link.source, link.target)))
        key = (
            endpoints,
            tuple(sorted(link.connectivity_node_keys)),
            link.source_line_segment_key,
        )
        existing = deduplicated.get(key)
        if existing is None:
            link.source, link.target = endpoints
            deduplicated[key] = link
        else:
            existing.evidence_edge_ids.update(link.evidence_edge_ids)
            for endpoint, terminal_ids in link.endpoint_terminal_ids.items():
                existing.endpoint_terminal_ids.setdefault(endpoint, set()).update(
                    terminal_ids
                )

    display_edges: list[DiagramEdge] = []
    for link in deduplicated.values():
        connectivity_keys = tuple(sorted(link.connectivity_node_keys))
        connectivity_raw_ids = tuple(
            sorted(
                nodes_by_id[key].raw_id
                for key in connectivity_keys
                if key in nodes_by_id
            )
        )
        signature = "|".join(
            (
                link.source,
                link.target,
                *connectivity_keys,
                link.source_line_segment_key or "",
            )
        )
        source_line_segment = (
            nodes_by_id[link.source_line_segment_key]
            if link.source_line_segment_key is not None
            else None
        )
        edge_id = (
            "derived:display_ac_line_segment:"
            + link.source_line_segment_key
            if link.source_line_segment_key is not None
            else "derived:display_equipment_link:" + signature
        )
        source_node = nodes_by_id[link.source]
        target_node = nodes_by_id[link.target]
        source_room = source_node.attributes.get("room_id")
        target_room = target_node.attributes.get("room_id")
        if source_room and target_room:
            relation_role = (
                "room_internal"
                if str(source_room) == str(target_room)
                else "room_boundary"
            )
        elif source_room or target_room:
            relation_role = "room_boundary"
        elif (
            source_node.attributes.get("view_role") == "boundary_stub"
            or target_node.attributes.get("view_role") == "boundary_stub"
            or (
                source_node.feeder_id
                and target_node.feeder_id
                and source_node.feeder_id != target_node.feeder_id
            )
        ):
            relation_role = "cross_link"
        else:
            relation_role = "unassigned"
        display_edge_role = (
            "feeder_line_segment"
            if source_line_segment is not None
            else "junction_spoke"
        )
        route_scope = (
            "feeder_global"
            if source_line_segment is not None
            else (
                "cross_link"
                if relation_role in {"room_boundary", "cross_link"}
                else "room_local"
            )
        )
        semantic_render_stage = (
            "final" if source_line_segment is not None else "deferred"
        )
        attributes = {
            "topology_semantics": (
                "display_projection_of_physical_ac_line_segment"
                if source_line_segment is not None
                else "display_projection_of_physical_incidence"
            ),
            "projection_role": (
                "ac_line_segment"
                if source_line_segment is not None
                else "incidence_connection"
            ),
            "display_edge_role": display_edge_role,
            "relation_role": relation_role,
            "route_scope": route_scope,
            "semantic_render_stage": semantic_render_stage,
            "connectivity_node_keys": connectivity_keys,
            "connectivity_node_raw_ids": connectivity_raw_ids,
            "source_terminal_ids": tuple(
                sorted(link.endpoint_terminal_ids.get(link.source, ()))
            ),
            "target_terminal_ids": tuple(
                sorted(link.endpoint_terminal_ids.get(link.target, ()))
            ),
        }
        evidence_edges = tuple(
            edge for edge in spec.edges if edge.edge_id in link.evidence_edge_ids
        )
        attributes.update(
            {
                "trace_path_indexes": tuple(
                    sorted(
                        {
                            value
                            for edge in evidence_edges
                            for value in _tuple_attribute_values(
                                edge.attributes, "trace_path_indexes"
                            )
                        }
                    )
                ),
                "backup_path_indexes": tuple(
                    sorted(
                        {
                            value
                            for edge in evidence_edges
                            for value in _tuple_attribute_values(
                                edge.attributes, "backup_path_indexes"
                            )
                        }
                    )
                ),
                "complete_current_corridor": any(
                    bool(edge.attributes.get("complete_current_corridor"))
                    for edge in evidence_edges
                ),
                "complete_backup_corridor": any(
                    bool(edge.attributes.get("complete_backup_corridor"))
                    for edge in evidence_edges
                ),
            }
        )
        if source_line_segment is not None:
            attributes.update(
                {
                    "source_line_segment_key": source_line_segment.node_id,
                    "source_line_segment_raw_id": source_line_segment.raw_id,
                    "source_line_segment_source_row_ids": tuple(
                        sorted(source_line_segment.source_row_ids)
                    ),
                    "source_line_segment_room_id": (
                        source_line_segment.attributes.get("room_id")
                    ),
                }
            )
        display_edges.append(
            DiagramEdge(
                edge_id=edge_id,
                source=link.source,
                target=link.target,
                kind=(
                    "display_ac_line_segment"
                    if source_line_segment is not None
                    else "display_equipment_link"
                ),
                physical=False,
                label=(
                    source_line_segment.label
                    if source_line_segment is not None
                    else "设备连接（显示投影）"
                ),
                evidence_edge_ids=tuple(sorted(link.evidence_edge_ids)),
                attributes=attributes,
            )
        )

    retained_connectivity_nodes = {
        endpoint
        for link in deduplicated.values()
        for endpoint in (link.source, link.target)
        if endpoint in nodes_by_id
        and nodes_by_id[endpoint].kind == "connectivity_node"
    }

    display_nodes = tuple(
        _display_projection_node(node)
        for node in spec.nodes
        if (
            node.kind in equipment_kinds
            and node.node_id not in projected_segments
        )
        or node.node_id in retained_connectivity_nodes
    )
    ordered_nodes = tuple(sorted(display_nodes, key=lambda node: node.node_id))
    ordered_edges = tuple(sorted(display_edges, key=lambda edge: edge.edge_id))
    display_edge_role_counts = dict(
        sorted(
            Counter(
                str(edge.attributes.get("display_edge_role", "unclassified"))
                for edge in ordered_edges
            ).items()
        )
    )
    relation_role_counts = dict(
        sorted(
            Counter(
                str(edge.attributes.get("relation_role", "unassigned"))
                for edge in ordered_edges
            ).items()
        )
    )
    route_scope_counts = dict(
        sorted(
            Counter(
                str(edge.attributes.get("route_scope", "unassigned"))
                for edge in ordered_edges
            ).items()
        )
    )
    semantic_render_stage_counts = dict(
        sorted(
            Counter(
                str(
                    edge.attributes.get(
                        "semantic_render_stage", "unassigned"
                    )
                )
                for edge in ordered_edges
            ).items()
        )
    )
    displayed_node_ids = {node.node_id for node in ordered_nodes}
    display_graph = DisplayGraph(
        projection_kind="single_line_equipment",
        source_diagram_id=spec.diagram_id,
        nodes=ordered_nodes,
        edges=ordered_edges,
        roots=tuple(root for root in spec.roots if root in displayed_node_ids),
        metadata={
            "source_diagram_kind": spec.kind,
            "source_node_count": len(spec.nodes),
            "source_edge_count": len(spec.edges),
            "display_node_count": len(ordered_nodes),
            "display_edge_count": len(ordered_edges),
            "retained_junction_count": len(retained_connectivity_nodes),
            "absorbed_terminal_endpoint_count": len(
                ordered_absorbed_terminal_endpoints
            ),
            "absorbed_terminal_endpoints": ordered_absorbed_terminal_endpoints,
            "incomplete_line_segment_node_count": len(incomplete_segments),
            "incomplete_line_segment_node_ids": tuple(sorted(incomplete_segments)),
            "display_edge_role_counts": display_edge_role_counts,
            "relation_role_counts": relation_role_counts,
            "route_scope_counts": route_scope_counts,
            "semantic_render_stage_counts": semantic_render_stage_counts,
        },
    )
    room_membership_resolution = resolve_room_memberships(
        display_graph.nodes, display_graph.edges
    )
    room_groups = build_room_groups(
        display_graph, resolution=room_membership_resolution
    )
    room_internal_edge_ids = {
        edge.edge_id
        for group in room_groups
        for edge in group.internal_edges
    }
    room_boundary_edge_ids = {
        port.display_edge_id
        for group in room_groups
        for port in group.boundary_ports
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
        for edge in display_graph.edges
    )
    display_graph = replace(
        display_graph,
        edges=classified_edges,
        room_groups=(),
        metadata={
            **display_graph.metadata,
            "relation_role_counts": dict(
                sorted(
                    Counter(
                        str(edge.attributes.get("relation_role", "unassigned"))
                        for edge in classified_edges
                    ).items()
                )
            ),
            "route_scope_counts": dict(
                sorted(
                    Counter(
                        str(edge.attributes.get("route_scope", "unassigned"))
                        for edge in classified_edges
                    ).items()
                )
            ),
        },
    )
    room_groups = build_room_groups(
        display_graph, resolution=room_membership_resolution
    )
    bus_groups = tuple(
        bus_group for room_group in room_groups for bus_group in room_group.bus_groups
    )
    bay_groups = tuple(
        bay_group for room_group in room_groups for bay_group in room_group.bay_groups
    )
    return replace(
        display_graph,
        room_groups=room_groups,
        metadata={
            **display_graph.metadata,
            "room_group_count": len(room_groups),
            "room_group_member_count": sum(
                len(group.members) for group in room_groups
            ),
            "room_internal_edge_count": sum(
                len(group.internal_edges) for group in room_groups
            ),
            "room_boundary_port_count": sum(
                len(group.boundary_ports) for group in room_groups
            ),
            "room_group_ids": tuple(group.room_id for group in room_groups),
            "room_membership_resolution_policy": (
                "sql_seed_then_one_hop_junction_then_bounded_equipment"
            ),
            "room_membership_unassigned_count": sum(
                evidence.room_id is None
                for evidence in room_membership_resolution.evidence_by_node.values()
            ),
            "bus_group_count": len(bus_groups),
            "physical_busbar_count": sum(
                len(group.busbar_nodes) for group in bus_groups
            ),
            "bus_backbone_junction_count": sum(
                len(group.backbone_junction_nodes) for group in bus_groups
            ),
            "bay_group_count": len(bay_groups),
            "bay_role_counts": dict(
                sorted(Counter(group.role for group in bay_groups).items())
            ),
            "bay_group_member_count": sum(
                len(group.members) for group in bay_groups
            ),
            "unassigned_room_member_count": sum(
                len(group.unassigned_member_node_ids) for group in room_groups
            ),
            "unassigned_room_boundary_port_count": sum(
                len(group.unassigned_boundary_port_ids) for group in room_groups
            ),
        },
    )


_CANDIDATE_CLASS_LABELS: Mapping[str, str] = {
    "confirmed_open_tie": "分位馈线联络",
    "open_structural_relation": "分位结构关系（非正式1.3）",
    "closed_cross_feeder_boundary": "合位馈线联络",
    "assumed_closed_cross_feeder": "合位馈线联络（无遥信，缺测默认）",
    "unknown_state_cross_feeder_boundary": "馈线联络（状态未知）",
    "conflict_state_cross_feeder_boundary": "馈线联络（状态冲突）",
    "same_feeder_section_switch": "同馈线分段开关",
    "source_bus_unreachable": "电源母线不可达",
    "sides_already_connected_without_candidate": "两侧已连通无候选",
    "terminal_room_excluded": "末端站房排除",
    "side_feeder_evidence_missing": "侧馈线证据缺失",
    "side_feeder_evidence_ambiguous": "侧馈线证据歧义",
    "invalid_terminal_structure": "端子结构异常",
}


def _relation_classification(relation: object) -> str:
    classification = relation.classification
    value = getattr(classification, "value", classification)
    if not value:
        raise ValueError("catalog relation has no classification")
    return str(value)


def _relation_classification_label(relation: object) -> str:
    value = _relation_classification(relation)
    return _CANDIDATE_CLASS_LABELS.get(value, value)


def _relation_status(relation: object) -> str:
    """Separate formal task-1 ties from other catalog relationships."""

    if bool(relation.confirmed_identity):
        return "confirmed_tie"
    return "catalog_functional_tie"


def _tie_state_projection(
    relation: object,
) -> dict[str, object]:
    """Project the catalog's required state evidence without fallback."""

    state = relation.operating_state
    if state is None:
        raise ValueError("catalog relation has no structured operating state")
    evidence = dict(relation.state_evidence)
    basis = str(relation.catalog_operating_basis)
    catalog_value = str(relation.catalog_operating_state)
    if not basis or not catalog_value:
        raise ValueError("catalog relation has no catalog operating state/basis")
    value = str(state.state.value)
    if basis == "telemetry_conflict":
        label = "状态冲突（遥信）"
    elif basis == "telemetry_unknown":
        label = "状态未知（遥信）"
    elif basis == "svg_graphic_open":
        label = "分位（SVG图形）"
    elif basis == "no_telemetry":
        label = "状态未知（无遥信）"
    elif value == "open":
        label = "分位（遥信）"
    elif value == "closed":
        label = "合位（遥信）"
    else:
        label = "状态未知（遥信）"
    return {
        "operating_state": value,
        "operating_state_label": label,
        "operating_basis": basis,
        "catalog_operating_state": catalog_value,
        "catalog_operating_basis": basis,
        "state_source": str(evidence["source"]),
        "observation_time": evidence["observation_time"],
        "state_source_row_ids": tuple(evidence["source_row_ids"]),
        "state_conflict": bool(evidence["conflict"])
        or basis == "telemetry_conflict",
        "state_defaulted": bool(evidence["defaulted"]),
        "state_evidence_complete": True,
        "state_evidence": evidence,
        **({
            "operating_state": "open",
            "operating_state_label": "分位（派生开断；原状态：" + label + "）",
            "operating_basis": "applied_operational_rectification",
            "state_source": "applied_operational_rectification",
            "state_defaulted": False,
        } if relation.state_view == "effective" and relation.effective_state.get("overridden") else {}),
        "state_view": relation.state_view,
        "effective_state": relation.effective_state,
        "catalog_state_label": label,
    }


def _catalog_base(catalog: TieRelationCatalog) -> dict[str, str]:
    return {
        "dataset_fingerprint": f"{catalog.run_id}/{catalog.snapshot_id}",
        "public_api_version": "catalog-projection",
        "context_version": "catalog",
        "schema_contract_version": catalog.source_schema_version,
    }


def _catalog_feeder_index(
    catalog: TieRelationCatalog,
) -> dict[str, Mapping[str, object]]:
    index: dict[str, Mapping[str, object]] = {}
    for raw in catalog.feeders:
        record = dict(raw)
        feeder_id = str(record.get("feeder_id") or "")
        if not feeder_id:
            raise ValueError("catalog feeder has no feeder_id")
        index[feeder_id] = record
    return index


def _catalog_feeder_node(
    record: Mapping[str, object],
    *,
    overview_role: str | None = None,
) -> DiagramNode:
    feeder_id = str(record["feeder_id"])
    station_id = str(record.get("station_id") or "") or None
    label = str(record.get("feeder_name") or feeder_id)
    return DiagramNode(
        node_id=f"derived:feeder:{feeder_id}",
        raw_id=feeder_id,
        kind="feeder",
        scope="distribution",
        label=label,
        symbol_key="feeder",
        feeder_id=feeder_id,
        station_id=station_id,
        attributes={
            "topology_semantics": "model_full_state_catalog_entity",
            "administrative_station_id": station_id,
            "catalog_start_station_id": station_id,
            "station_name": record.get("station_name"),
            "overview_role": overview_role,
            "catalog_feeder": dict(record),
        },
    )


def _catalog_tie_feeder_port(
    relation: object,
    *,
    side: str,
    record: Mapping[str, object],
    focus_feeder_id: str | None,
) -> DiagramNode:
    feeder_id = str(record["feeder_id"])
    station_id = str(record.get("station_id") or "") or None
    switch_key = getattr(relation, "switch_key")
    side_payload = _catalog_side_payload(relation, side)
    return DiagramNode(
        node_id=(
            f"derived:catalog_tie_feeder_port:{switch_key.stable_id}:"
            f"{side}:{feeder_id}"
        ),
        raw_id=feeder_id,
        kind="tie_feeder_port",
        scope="distribution",
        label=str(record.get("feeder_name") or feeder_id),
        symbol_key="feeder",
        feeder_id=feeder_id,
        station_id=station_id,
        attributes={
            "topology_semantics": "model_catalog_feeder_port_projection",
            "must_not_enter_physical_topology": True,
            "relation_id": relation.relation_id,
            "switch_node_key": switch_key.stable_id,
            "side": side.upper(),
            "side_role": (
                "focus" if focus_feeder_id == feeder_id else "partner"
            ),
            "side_node_id": side_payload.get("node_id"),
            "side_evidence": side_payload,
            "display_label": str(record.get("feeder_name") or feeder_id),
            "catalog_feeder": dict(record),
        },
    )


def _catalog_side_payload(relation: object, side: str) -> dict[str, object]:
    payload = dict(getattr(relation, f"side_{side}"))
    if not payload.get("node_id"):
        raise ValueError(
            f"catalog relation {getattr(relation, 'relation_id', '')!r} "
            f"has no side_{side}.node_id"
        )
    return payload


def _catalog_switch_node(relation: object) -> DiagramNode:
    switch_key = getattr(relation, "switch_key")
    switch_id = switch_key.raw_id
    switch_name = str(getattr(relation, "switch_name", "") or switch_id)
    state_projection = _tie_state_projection(relation)
    state_rows = tuple(state_projection["state_source_row_ids"])
    relation_rows = tuple(getattr(relation, "source_row_ids", ()))
    side_a = _catalog_side_payload(relation, "a")
    side_b = _catalog_side_payload(relation, "b")
    relation_sources = tuple(relation.relation_sources)
    return DiagramNode(
        node_id=f"derived:tie_switch:{switch_key.stable_id}",
        raw_id=switch_id,
        kind="tie_switch",
        scope=switch_key.scope.value,
        label=switch_name,
        symbol_key=str(getattr(relation, "switch_type", "") or "tie_switch"),
        source_row_ids=tuple(sorted(set(relation_rows) | set(state_rows))),
        attributes={
            "topology_node_key": switch_key.stable_id,
            "display_label": (
                f"{switch_name} · {switch_id} · "
                f"{state_projection['operating_state_label']}"
            ),
            "display_label_reason": "catalog_relation_with_state_basis",
            "relation_id": relation.relation_id,
            "switch_type": relation.switch_type,
            "room_id": relation.room_id,
            "room_name": relation.room_name,
            "feeder_a_id": str(getattr(relation, "feeder_a_id")),
            "feeder_b_id": str(getattr(relation, "feeder_b_id")),
            "side_node_keys": tuple(
                key.stable_id for key in getattr(relation, "side_node_keys", ())
            ),
            "side_a": side_a,
            "side_b": side_b,
            **state_projection,
            "classification": _relation_classification(relation),
            "classification_label": _relation_classification_label(relation),
            "relation_status": _relation_status(relation),
            "confirmed_identity": bool(relation.confirmed_identity),
            "relation_sources": relation_sources,
            "topology_semantics": "model_full_state_catalog_projection",
            "must_not_enter_physical_topology": True,
        },
    )


def _catalog_tie_edge(
    relation: object,
    *,
    side: str,
    feeder_id: str,
    switch_node: DiagramNode,
    source_node_id: str | None = None,
    cross_station: bool = False,
    edge_prefix: str = "tie",
) -> DiagramEdge:
    side_payload = _catalog_side_payload(relation, side)
    side_index = 0 if side == "a" else 1
    side_keys = tuple(getattr(relation, "side_node_keys", ()))
    if len(side_keys) != 2:
        raise ValueError("catalog relation must have exactly two side node keys")
    side_key = side_keys[side_index]
    state_rows = tuple(
        dict(relation.state_evidence)["source_row_ids"]
    )
    classification = _relation_classification(relation)
    classification_label = _relation_classification_label(relation)
    label = (
        f"跨站{classification_label}" if cross_station else classification_label
    )
    return DiagramEdge(
        edge_id=(
            f"derived:{edge_prefix}:{relation.relation_id}:"
            f"{side}:{feeder_id}"
        ),
        source=source_node_id or f"derived:feeder:{feeder_id}",
        target=switch_node.node_id,
        kind=classification,
        physical=False,
        label=label,
        source_row_ids=state_rows,
        attributes={
            "topology_semantics": "model_catalog_side_evidence_projection",
            "must_not_enter_physical_topology": True,
            "relation_id": relation.relation_id,
            "switch_node_key": getattr(relation, "switch_key").stable_id,
            "side": side.upper(),
            "side_feeder_id": feeder_id,
            "side_connectivity_node_key": side_key.stable_id,
            "side_node_id": side_payload.get("node_id"),
            "side_evidence": side_payload,
            "side_evidence_equipment_ids": tuple(
                side_payload.get("adjacent_equipment_ids") or ()
            ),
            "side_evidence_equipment_names": tuple(
                side_payload.get("adjacent_equipment_names") or ()
            ),
            "source_anchor_ids": tuple(side_payload.get("source_anchor_ids") or ()),
            "source_reachable": bool(side_payload.get("source_anchor_ids")),
            "representative_source_path": tuple(
                side_payload.get("representative_path") or ()
            ),
            "path_equipment_ids": tuple(
                side_payload.get("path_equipment_ids") or ()
            ),
            "classification": classification,
            "classification_label": classification_label,
            "relation_status": _relation_status(relation),
            "confirmed_identity": bool(relation.confirmed_identity),
            "cross_station": cross_station,
        },
    )


def _catalog_display_relations(
    catalog: TieRelationCatalog,
) -> tuple[object, ...]:
    return tuple(
        sorted(
            (
                relation
                for relation in catalog.display_relations
                if str(relation.feeder_a_id) != str(relation.feeder_b_id)
            ),
            key=lambda relation: (
                str(relation.feeder_a_id),
                str(relation.feeder_b_id),
                str(relation.relation_id),
            ),
        )
    )


def _catalog_functional_relations(
    catalog: TieRelationCatalog,
) -> tuple[object, ...]:
    return tuple(
        sorted(
            catalog.functional_relations,
            key=lambda relation: (
                str(relation.feeder_a_id),
                str(relation.feeder_b_id),
                str(relation.relation_id),
            ),
        )
    )


def _relation_has_feeder(relation: object, feeder_ids: set[str]) -> bool:
    return bool(
        feeder_ids
        & {str(relation.feeder_a_id), str(relation.feeder_b_id)}
    )


def _catalog_relation_counts(
    catalog: TieRelationCatalog,
    display_relations: tuple[object, ...],
    functional_relations: tuple[object, ...],
) -> dict[str, object]:
    return {
        "catalog_relation_count": len(_catalog_display_relations(catalog)),
        "catalog_confirmed_relation_count": len(catalog.confirmed_relations),
        "catalog_functional_relation_count": len(catalog.functional_relations),
        "display_relation_count": len(display_relations),
        "functional_relation_count": len(functional_relations),
        "hidden_same_feeder_relation_count": sum(
            r.feeder_a_id == r.feeder_b_id for r in functional_relations
        ),
        "hidden_non_deterministic_relation_count": sum(
            r.feeder_a_id != r.feeder_b_id and not r.display_eligible
            for r in functional_relations
        ),
        "display_class_counts": dict(
            sorted(Counter(_relation_classification(item) for item in display_relations).items())
        ),
    }


def build_tie_relation_diagram(
    catalog: TieRelationCatalog,
    *,
    focus_feeder_id: str | None = None,
) -> DiagramSpec:
    """Project the model full-state catalog into the tie_relation relation view."""

    feeder_index = _catalog_feeder_index(catalog)
    focus_id = str(focus_feeder_id) if focus_feeder_id is not None else None
    if focus_id is not None and focus_id not in feeder_index:
        raise LookupError(f"catalog feeder {focus_id!r} not found")
    display_relations = _catalog_display_relations(catalog)
    functional_relations = _catalog_functional_relations(catalog)
    if focus_id is not None:
        focus_set = {focus_id}
        display_relations = tuple(
            item for item in display_relations if _relation_has_feeder(item, focus_set)
        )
        functional_relations = tuple(
            item for item in functional_relations if _relation_has_feeder(item, focus_set)
        )

    feeder_ids = {
        feeder_id
        for relation in display_relations
        for feeder_id in (str(relation.feeder_a_id), str(relation.feeder_b_id))
    }
    if focus_id is not None:
        feeder_ids.add(focus_id)
    missing_feeders = sorted(feeder_ids - set(feeder_index))
    if missing_feeders:
        raise ValueError(
            "catalog relations reference missing feeders: " + ", ".join(missing_feeders)
        )

    nodes: list[DiagramNode] = []
    edges: list[DiagramEdge] = []
    focus_roots: list[str] = []
    for relation in display_relations:
        switch_node = _catalog_switch_node(relation)
        nodes.append(switch_node)
        for side, feeder_id in (
            ("a", str(relation.feeder_a_id)),
            ("b", str(relation.feeder_b_id)),
        ):
            feeder_port = _catalog_tie_feeder_port(
                relation,
                side=side,
                record=feeder_index[feeder_id],
                focus_feeder_id=focus_id,
            )
            nodes.append(feeder_port)
            if feeder_id == focus_id:
                focus_roots.append(feeder_port.node_id)
            edges.append(
                _catalog_tie_edge(
                    relation,
                    side=side,
                    feeder_id=feeder_id,
                    switch_node=switch_node,
                    source_node_id=feeder_port.node_id,
                    edge_prefix="catalog_tie",
                )
            )
    if not display_relations and focus_id is not None:
        focus_node = _catalog_feeder_node(feeder_index[focus_id])
        nodes.append(focus_node)
        focus_roots.append(focus_node.node_id)

    partner_ids = tuple(
        sorted(feeder_id for feeder_id in feeder_ids if feeder_id != focus_id)
    )
    focus_label = (
        str(feeder_index[focus_id].get("feeder_name") or focus_id)
        if focus_id is not None
        else None
    )
    relation_counts = _catalog_relation_counts(
        catalog, display_relations, functional_relations
    )
    return DiagramSpec(
        kind="tie_relation",
        diagram_id=(
            f"tie_relation:focus:{focus_id}"
            if focus_id is not None
            else "tie_relation:all_catalog"
        ),
        title=(
            f"{focus_label} 馈线联络关系图"
            if focus_label is not None
            else "单线联络关系图"
        ),
        description=(
            "直接投影 模型全状态联络目录中的确定性跨馈线关系。"
            "分位、遥信合位和缺测默认合位进入主图；未知、冲突及同馈线关系仅保留审计统计。"
        ),
        nodes=tuple(sorted(nodes, key=lambda item: item.node_id)),
        edges=tuple(sorted(edges, key=lambda item: item.edge_id)),
        diagnostics=_stable_diagnostics(catalog.diagnostics),
        roots=tuple(sorted(focus_roots)),
        metadata={
            "relation_source": "model_full_state_feeder_tie_catalog",
            "relation_source_path": str(catalog.source_path),
            "relation_source_status": catalog.source_status,
            "relation_source_schema_version": catalog.source_schema_version,
            "run_id": catalog.run_id,
            "snapshot_id": catalog.snapshot_id,
            "focus_feeder_id": focus_id,
            "focus_partner_feeder_ids": partner_ids,
            "focus_displayed_switch_count": len(display_relations),
            "focus_confirmed_switch_count": sum(
                _relation_status(item) == "confirmed_tie"
                for item in display_relations
            ),
            "focus_functional_relation_count": len(functional_relations),
            "focus_hidden_non_deterministic_relation_count": relation_counts["hidden_non_deterministic_relation_count"],
            "focus_hidden_same_feeder_relation_count": relation_counts["hidden_same_feeder_relation_count"],
            "display_relation_scope": "catalog_display_relations",
            "audit_relation_scope": "catalog_functional_relations",
            "relationship_semantics": "catalog_non_physical_projection",
            "same_feeder_side_port_count": 0,
            "tie_candidate_class_node_count": 0,
            "coordinate_semantics": "non_geographical",
            **relation_counts,
            "state_view": catalog.state_view,
            "state_view_label": ("修后计算状态（非现场遥信）" if catalog.state_view == "effective"
                                 else "目录依据状态（未叠加派生开断）"),
        },
        **_catalog_base(catalog),
    )


def _resolve_catalog_station(
    feeder_index: Mapping[str, Mapping[str, object]],
    selector: str,
) -> tuple[str, str, str]:
    query = str(selector).strip()
    if not query:
        raise ValueError("station selector must not be empty")
    stations = {
        (str(record.get("station_id") or ""), str(record.get("station_name") or ""))
        for record in feeder_index.values()
        if record.get("station_id")
    }
    exact_id = sorted(item for item in stations if item[0] == query)
    folded = query.casefold()
    exact_name = sorted(item for item in stations if item[1].casefold() == folded)
    prefix = sorted(item for item in stations if item[1].casefold().startswith(folded))
    matches = exact_id or exact_name or prefix
    if len(matches) != 1:
        values = ", ".join(f"{item[0]}:{item[1]}" for item in matches[:20])
        reason = "ambiguous" if matches else "not found"
        suffix = f"; candidates={values}" if values else ""
        raise LookupError(f"catalog station {selector!r} {reason}{suffix}")
    station_id, station_name = matches[0]
    matched_by = "raw_id" if exact_id else "exact_name" if exact_name else "unique_name_prefix"
    return station_id, station_name or station_id, matched_by


def build_station_overview_diagram(
    catalog: TieRelationCatalog,
    *,
    station_selector: str = "SUB004",
) -> DiagramSpec:
    """Project one catalog station, all its feeders, and one-hop partners."""

    feeder_index = _catalog_feeder_index(catalog)
    station_id, station_name, matched_by = _resolve_catalog_station(
        feeder_index, station_selector
    )
    core = {
        feeder_id
        for feeder_id, record in feeder_index.items()
        if str(record.get("station_id") or "") == station_id
    }
    display_relations = tuple(
        relation
        for relation in _catalog_display_relations(catalog)
        if _relation_has_feeder(relation, core)
    )
    functional_relations = tuple(
        relation
        for relation in _catalog_functional_relations(catalog)
        if _relation_has_feeder(relation, core)
    )
    all_feeders = set(core)
    for relation in display_relations:
        all_feeders.update(
            (str(relation.feeder_a_id), str(relation.feeder_b_id))
        )
    missing_feeders = sorted(all_feeders - set(feeder_index))
    if missing_feeders:
        raise ValueError(
            "catalog relations reference missing feeders: " + ", ".join(missing_feeders)
        )
    external_feeders = all_feeders - core
    station_records = {
        str(feeder_index[feeder_id].get("station_id") or ""): str(
            feeder_index[feeder_id].get("station_name")
            or feeder_index[feeder_id].get("station_id")
            or ""
        )
        for feeder_id in all_feeders
        if feeder_index[feeder_id].get("station_id")
    }
    external_station_ids = sorted(set(station_records) - {station_id})
    station_node_id = f"derived:station:{station_id}"
    nodes: list[DiagramNode] = [
        DiagramNode(
            node_id=station_node_id,
            raw_id=station_id,
            kind="station",
            scope="transmission",
            label=station_name,
            symbol_key="station",
            station_id=station_id,
            attributes={
                "topology_semantics": "model_full_state_catalog_entity",
                "overview_role": "center_station",
                "station_selector": station_selector,
            },
        )
    ]
    nodes.extend(
        DiagramNode(
            node_id=f"derived:station:{external_id}",
            raw_id=external_id,
            kind="station",
            scope="transmission",
            label=station_records[external_id],
            symbol_key="station",
            station_id=external_id,
            attributes={
                "topology_semantics": "model_full_state_catalog_entity",
                "overview_role": "one_hop_external_station",
                "focus_station_id": station_id,
            },
        )
        for external_id in external_station_ids
    )
    nodes.extend(
        _catalog_feeder_node(
            feeder_index[feeder_id],
            overview_role=(
                "center_station_feeder"
                if feeder_id in core
                else "one_hop_external_feeder"
            ),
        )
        for feeder_id in sorted(all_feeders)
    )

    edges: list[DiagramEdge] = []
    for feeder_id in sorted(all_feeders):
        owner_station_id = str(feeder_index[feeder_id].get("station_id") or "")
        if not owner_station_id:
            continue
        edges.append(
            DiagramEdge(
                edge_id=(
                    "derived:administrative_membership:"
                    f"{owner_station_id}:{feeder_id}"
                ),
                source=f"derived:station:{owner_station_id}",
                target=f"derived:feeder:{feeder_id}",
                kind="administrative_membership",
                physical=False,
                label="目录归属",
                attributes={
                    "topology_semantics": "model_catalog_administrative_membership",
                    "must_not_enter_physical_topology": True,
                    "start_station_id": owner_station_id,
                    "focus_station_id": station_id,
                    "catalog_feeder": dict(feeder_index[feeder_id]),
                },
            )
        )
    for relation in display_relations:
        switch_node = _catalog_switch_node(relation)
        nodes.append(switch_node)
        feeder_a = str(relation.feeder_a_id)
        feeder_b = str(relation.feeder_b_id)
        station_a = str(feeder_index[feeder_a].get("station_id") or "")
        station_b = str(feeder_index[feeder_b].get("station_id") or "")
        cross_station = bool(station_a and station_b and station_a != station_b)
        for side, feeder_id in (("a", feeder_a), ("b", feeder_b)):
            edges.append(
                _catalog_tie_edge(
                    relation,
                    side=side,
                    feeder_id=feeder_id,
                    switch_node=switch_node,
                    cross_station=cross_station,
                    edge_prefix="station_catalog_tie",
                )
            )

    relation_counts = _catalog_relation_counts(
        catalog, display_relations, functional_relations
    )
    return DiagramSpec(
        kind="station_total",
        diagram_id=f"station_total:{station_id}",
        title=f"{station_selector}变电站下所有线路的联络关系图",
        description=(
            "直接投影 模型全状态目录，以指定变电站为中心展示目录中的全部馈线、"
            "确定性联络及一跳对侧馈线。未知、冲突及同馈线关系仅保留审计统计。"
        ),
        nodes=tuple(sorted(nodes, key=lambda item: item.node_id)),
        edges=tuple(sorted(edges, key=lambda item: item.edge_id)),
        diagnostics=_stable_diagnostics(catalog.diagnostics),
        roots=(station_node_id,),
        metadata={
            "relation_source": "model_full_state_feeder_tie_catalog",
            "relation_source_path": str(catalog.source_path),
            "relation_source_status": catalog.source_status,
            "relation_source_schema_version": catalog.source_schema_version,
            "run_id": catalog.run_id,
            "snapshot_id": catalog.snapshot_id,
            "test_task_id": "station_total",
            "focus_station_id": station_id,
            "focus_station_selector": station_selector,
            "drawing_primary_group": "substation_bus_with_feeder_bays",
            "station_id": station_id,
            "station_name": station_name,
            "selector": station_selector,
            "selector_matched_by": matched_by,
            "station_core_feeder_count": len(core),
            "station_one_hop_external_feeder_count": len(external_feeders),
            "station_one_hop_external_station_count": len(external_station_ids),
            "station_confirmed_tie_count": sum(
                _relation_status(item) == "confirmed_tie"
                for item in display_relations
            ),
            "station_display_relation_count": len(display_relations),
            "station_display_class_counts": dict(
                sorted(
                    Counter(
                        _relation_classification(item) for item in display_relations
                    ).items()
                )
            ),
            "station_functional_relation_count": len(functional_relations),
            "station_hidden_non_deterministic_relation_count": relation_counts["hidden_non_deterministic_relation_count"],
            "station_hidden_same_feeder_relation_count": relation_counts["hidden_same_feeder_relation_count"],
            "display_relation_scope": "catalog_display_relations",
            "audit_relation_scope": "catalog_functional_relations",
            "same_feeder_side_port_count": 0,
            "membership_edge_semantics": "model_catalog_administrative_membership",
            "coordinate_semantics": "non_geographical",
            **relation_counts,
            "state_view": catalog.state_view,
            "state_view_label": ("修后计算状态（非现场遥信）" if catalog.state_view == "effective"
                                 else "目录依据状态（未叠加派生开断）"),
        },
        **_catalog_base(catalog),
    )


def _target_matches(topology: IncidenceTopology, selector: str) -> tuple[TopologyNode, ...]:
    """Return target candidates using the public ID/name/prefix precedence."""

    query = str(selector).strip()
    candidates = tuple(
        node for node in topology.nodes if node.key.kind is NodeKind.EQUIPMENT
    )
    exact_id = tuple(node for node in candidates if node.key.raw_id == query)
    if exact_id:
        return exact_id
    folded = query.casefold()
    exact_name = tuple(
        node for node in candidates if node.name and node.name.casefold() == folded
    )
    if exact_name:
        return exact_name
    return tuple(
        node
        for node in candidates
        if node.name and node.name.casefold().startswith(folded)
    )


def _feeder_label(
    feeder_id: str | None,
    feeder_names: Mapping[str, str] | None,
) -> str:
    identifier = str(feeder_id or "").strip() or "<无馈线归属>"
    name = str((feeder_names or {}).get(identifier) or "").strip()
    return f"{name} ({identifier})" if name and name != identifier else identifier


def _filter_target_matches_by_feeder(
    matches: tuple[TopologyNode, ...],
    feeder_selector: str,
    feeder_names: Mapping[str, str] | None = None,
) -> tuple[TopologyNode, ...]:
    query = str(feeder_selector).strip()
    if not query:
        return matches
    folded = query.casefold()
    feeder_ids = {
        str(node.feeder_id).strip()
        for node in matches
        if node.feeder_id is not None and str(node.feeder_id).strip()
    }
    matching_ids = {
        feeder_id
        for feeder_id in feeder_ids
        if feeder_id.casefold() == folded
        or str((feeder_names or {}).get(feeder_id) or "").casefold() == folded
    }
    return tuple(node for node in matches if str(node.feeder_id or "").strip() in matching_ids)


def _target_ambiguity_error(
    selector: str,
    matches: tuple[TopologyNode, ...],
    *,
    feeder_selector: str | None = None,
) -> LookupError:
    ids = ",".join(sorted(node.key.raw_id for node in matches))
    reason = "ambiguous" if matches else "not found"
    suffix = f"; candidates={ids}" if ids else ""
    if feeder_selector and matches:
        reason = f"ambiguous within feeder {feeder_selector!r}"
    return LookupError(f"equipment target {selector!r} {reason}{suffix}")


def resolve_target_node(
    topology: IncidenceTopology,
    selector: str,
    *,
    feeder_selector: str | None = None,
    feeder_names: Mapping[str, str] | None = None,
) -> TopologyNode:
    """Resolve an equipment target by ID/name/prefix and optional feeder."""

    matches = _target_matches(topology, selector)
    if feeder_selector:
        matches = _filter_target_matches_by_feeder(
            matches, feeder_selector, feeder_names
        )
    if len(matches) == 1:
        return matches[0]
    raise _target_ambiguity_error(
        selector,
        matches,
        feeder_selector=feeder_selector,
    )


def resolve_target_node_interactive(
    topology: IncidenceTopology,
    selector: str,
    *,
    feeder_selector: str | None = None,
    feeder_names: Mapping[str, str] | None = None,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> TopologyNode:
    """Resolve a target, asking for its feeder only when the name is ambiguous.

    The prompt is deliberately based on feeder identity rather than a fixed
    device label.  This keeps repeated names such as ``刀闸0023`` selectable
    while preserving the fast path for unique IDs and names.
    """

    matches = _target_matches(topology, selector)
    if feeder_selector:
        filtered = _filter_target_matches_by_feeder(
            matches, feeder_selector, feeder_names
        )
        if len(filtered) == 1:
            return filtered[0]
        if filtered:
            matches = filtered
        else:
            raise _target_ambiguity_error(
                selector,
                (),
                feeder_selector=feeder_selector,
            )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise _target_ambiguity_error(selector, matches)

    grouped: dict[str, list[TopologyNode]] = {}
    for node in sorted(
        matches,
        key=lambda item: (str(item.feeder_id or ""), item.key.raw_id),
    ):
        grouped.setdefault(str(node.feeder_id or "").strip(), []).append(node)
    feeder_ids = tuple(sorted(grouped))

    output_func(
        f"目标设备 {selector!r} 在多个馈线上存在，请选择所属馈线："
    )
    for index, feeder_id in enumerate(feeder_ids, start=1):
        candidate_ids = ", ".join(node.key.raw_id for node in grouped[feeder_id])
        output_func(
            f"  {index}. {_feeder_label(feeder_id, feeder_names)}；"
            f"候选设备 ID：{candidate_ids}"
        )

    while True:
        try:
            answer = str(input_func("请输入馈线序号、馈线 ID 或馈线名称：")).strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise LookupError(
                f"equipment target {selector!r} ambiguous; "
                "未完成馈线选择。请在可交互终端运行，或使用 --target-feeder。"
            ) from exc
        selected_ids: tuple[str, ...] = ()
        if answer.isdigit() and 1 <= int(answer) <= len(feeder_ids):
            selected_ids = (feeder_ids[int(answer) - 1],)
        else:
            folded = answer.casefold()
            selected_ids = tuple(
                feeder_id
                for feeder_id in feeder_ids
                if feeder_id.casefold() == folded
                or str((feeder_names or {}).get(feeder_id) or "").casefold()
                == folded
            )
        if len(selected_ids) == 1:
            selected = tuple(grouped[selected_ids[0]])
            if len(selected) == 1:
                return selected[0]
            output_func(
                "所选馈线仍有多个同名设备，请输入其中一个设备 ID："
                + ", ".join(node.key.raw_id for node in selected)
            )
            while True:
                try:
                    raw_id = str(input_func("请输入设备 ID：")).strip()
                except (EOFError, KeyboardInterrupt) as exc:
                    raise LookupError(
                        f"equipment target {selector!r} ambiguous within feeder "
                        f"{selected_ids[0]!r}; 未完成设备 ID 选择。"
                    ) from exc
                chosen = tuple(
                    node for node in selected if node.key.raw_id == raw_id
                )
                if len(chosen) == 1:
                    return chosen[0]
                output_func("输入无效，请输入上面列出的设备 ID。")
        output_func("输入无效，请重新选择上面列出的馈线。")


def build_supply_trace_diagram(
    topology: IncidenceTopology,
    snapshot: OperatingSnapshot,
    trace_result: object,
    *,
    complete: bool = False,
) -> DiagramSpec:
    """Build the union of returned topology-reachable source paths.

    ``complete=True`` additionally materializes the complete shortest-path
    corridors to every reachable source anchor, using the trace engine's
    predecessor-DAG evidence rather than the capped path list.  This is the
    supply_trace mode; the default remains the historical compact union.
    """

    paths = tuple(getattr(trace_result, "paths", ()))
    backup_paths = tuple(getattr(trace_result, "backup_paths", ()))
    backup_switch_keys = {
        getattr(path, "tie_switch_key") for path in backup_paths
    }
    target_key: NodeKey = getattr(trace_result, "target_key")
    nodes_by_key = topology.nodes_by_key
    states_by_key = snapshot.states_by_key
    source_anchor_keys = {
        anchor.connectivity_node_key
        for anchor in getattr(trace_result, "source_anchors", ())
    }
    source_bus_keys = {
        bus.equipment_key
        for bus in getattr(trace_result, "source_buses", ())
    }
    selected_keys: set[NodeKey] = {target_key}
    selected_edge_ids: set[str] = set()
    complete_current_keys: set[NodeKey] = set()
    complete_current_edge_ids: set[str] = set()
    complete_backup_keys: set[NodeKey] = set()
    complete_backup_edge_ids: set[str] = set()
    if complete:
        from .trace import _complete_current_trace_corridor

        (
            complete_current_keys,
            complete_current_edge_ids,
            complete_source_bus_keys,
        ) = _complete_current_trace_corridor(topology, snapshot, trace_result)
        for path in backup_paths:
            complete_backup_keys.update(getattr(path, "node_keys", ()))
            complete_backup_edge_ids.update(
                str(value) for value in getattr(path, "edge_ids", ())
            )
        source_bus_keys.update(complete_source_bus_keys)
        source_bus_keys.update(
            getattr(path, "source_bus_key")
            for path in backup_paths
            if getattr(path, "source_bus_key", None) is not None
        )
        selected_keys.update(complete_current_keys | complete_backup_keys)
        selected_edge_ids.update(complete_current_edge_ids | complete_backup_edge_ids)
    path_indexes_by_node: dict[NodeKey, set[int]] = {}
    path_indexes_by_edge: dict[str, set[int]] = {}
    backup_indexes_by_node: dict[NodeKey, set[int]] = {}
    backup_indexes_by_edge: dict[str, set[int]] = {}
    for index, path in enumerate(paths, start=1):
        node_keys = tuple(getattr(path, "node_keys", ()))
        edge_ids = tuple(str(value) for value in getattr(path, "edge_ids", ()))
        selected_keys.update(node_keys)
        selected_edge_ids.update(edge_ids)
        for key in node_keys:
            path_indexes_by_node.setdefault(key, set()).add(index)
        for edge_id in edge_ids:
            path_indexes_by_edge.setdefault(edge_id, set()).add(index)
    for index, path in enumerate(backup_paths, start=1):
        node_keys = tuple(getattr(path, "node_keys", ()))
        edge_ids = tuple(str(value) for value in getattr(path, "edge_ids", ()))
        selected_keys.update(node_keys)
        selected_edge_ids.update(edge_ids)
        for key in node_keys:
            backup_indexes_by_node.setdefault(key, set()).add(index)
        for edge_id in edge_ids:
            backup_indexes_by_edge.setdefault(edge_id, set()).add(index)

    upstream_endpoints = {
        path.node_keys[-1]: path.resolution_reason
        for path in trace_result.paths if path.source_bus is None and path.node_keys
    }
    nodes: list[DiagramNode] = []
    for key in sorted(selected_keys):
        source = nodes_by_key.get(key)
        if source is None:
            continue
        diagram_node = _from_topology_node(source, states_by_key)
        attributes = dict(diagram_node.attributes)
        attributes.update(
            {
                "trace_path_indexes": tuple(sorted(path_indexes_by_node.get(key, ()))),
                "backup_path_indexes": tuple(
                    sorted(backup_indexes_by_node.get(key, ()))
                ),
                "trace_role": (
                    "target"
                    if key == target_key
                    else "upstream_endpoint"
                    if key in upstream_endpoints
                    else "source_bus"
                    if key in source_bus_keys
                    else "source_anchor"
                    if key in source_anchor_keys
                    else "path"
                ),
                "counterfactual_tie_switch": key in backup_switch_keys,
                "complete_current_corridor": key in complete_current_keys,
                "complete_backup_corridor": key in complete_backup_keys,
            }
        )
        nodes.append(
            DiagramNode(
                node_id=diagram_node.node_id,
                raw_id=diagram_node.raw_id,
                kind=diagram_node.kind,
                scope=diagram_node.scope,
                label=(
                    f"{diagram_node.label}（上游开关阻断）"
                    if upstream_endpoints.get(key) == "upstream_switch_blocked"
                    else f"SQL上游终点：{key.raw_id}（源母线未解析）"
                    if key in upstream_endpoints else diagram_node.label
                ),
                symbol_key=diagram_node.symbol_key,
                feeder_id=diagram_node.feeder_id,
                station_id=diagram_node.station_id,
                source_row_ids=diagram_node.source_row_ids,
                attributes=attributes,
            )
        )
    omitted_anchor_keys = tuple(sorted(source_anchor_keys - selected_keys))
    omitted_anchor_node_ids: list[str] = []
    for key in omitted_anchor_keys:
        source = nodes_by_key.get(key)
        if source is None:
            continue
        summary_id = f"derived:omitted_source_anchor:{key.stable_id}"
        omitted_anchor_node_ids.append(summary_id)
        nodes.append(
            DiagramNode(
                node_id=summary_id,
                raw_id=key.raw_id,
                kind="source_anchor_summary",
                scope=key.scope.value,
                label=f"可达电源（路径未展开）：{source.name or key.raw_id}",
                symbol_key=NodeKind.CONNECTIVITY_NODE.value,
                feeder_id=source.feeder_id,
                station_id=source.station_id,
                source_row_ids=source.source_row_ids,
                attributes={
                    "topology_semantics": "derived_summary_non_physical",
                    "trace_role": "reachable_source_anchor_path_not_materialized",
                    "topology_node_key": key.stable_id,
                    "reason": "global_path_materialization_cap",
                },
            )
        )
    edges = tuple(
        DiagramEdge(
            edge_id=edge.edge_id,
            source=edge.source.stable_id,
            target=edge.target.stable_id,
            kind=edge.kind.value,
            physical=True,
            source_row_ids=edge.source_row_ids,
            evidence_edge_ids=(edge.edge_id,),
            attributes={
                "topology_semantics": "physical_incidence",
                "trace_path_indexes": tuple(
                    sorted(path_indexes_by_edge.get(edge.edge_id, ()))
                ),
                "backup_path_indexes": tuple(
                    sorted(backup_indexes_by_edge.get(edge.edge_id, ()))
                ),
                "complete_current_corridor": edge.edge_id in complete_current_edge_ids,
                "complete_backup_corridor": edge.edge_id in complete_backup_edge_ids,
            },
        )
        for edge in sorted(topology.edges, key=lambda item: item.edge_id)
        if edge.edge_id in selected_edge_ids
        and edge.source in selected_keys
        and edge.target in selected_keys
    )
    source_roots = tuple(
        sorted(
            {
                bus.equipment_key.stable_id
                for bus in getattr(trace_result, "source_buses", ())
                if bus.equipment_key in selected_keys
            }
            | {
                getattr(anchor, "connectivity_node_key").stable_id
                for anchor in getattr(trace_result, "source_anchors", ())
                if getattr(anchor, "connectivity_node_key", None) in selected_keys
            }
        )
    ) + tuple(sorted(omitted_anchor_node_ids))
    mode = getattr(trace_result, "mode", "definite")
    mode_value = getattr(mode, "value", str(mode))
    local_diagnostics = list(getattr(trace_result, "diagnostics", ()))
    if not paths:
        local_diagnostics.append(
            Diagnostic(
                code="no_source_trace_path",
                severity=DiagnosticSeverity.WARNING,
                subject=target_key.stable_id,
                message="No topology-reachable source anchor was found in this trace mode.",
                raw_target_id=target_key.raw_id,
            )
        )
    if omitted_anchor_keys:
        local_diagnostics.append(
            Diagnostic(
                code="reachable_source_paths_not_materialized",
                severity=DiagnosticSeverity.INFO,
                subject=target_key.stable_id,
                message=(
                    f"{len(omitted_anchor_keys)} reachable source anchor(s) are "
                    "shown as non-physical summary nodes because the global "
                    "path evidence limit was reached."
                ),
                raw_target_id=target_key.raw_id,
                candidate_node_keys=omitted_anchor_keys,
            )
        )
    return DiagramSpec(
        kind="supply_trace",
        diagram_id=f"supply_trace:{target_key.stable_id}:{mode_value}",
        title=f"电源追溯路径图：{target_key.raw_id}",
        description=(
            "展示当前开关状态下从目标设备到电源母线或已知主配接口的拓扑可达路径，"
            "区分上游未解析与跨馈线、跨站来源，"
            "并记录闭合常开开关后的反事实备供路径；不代表潮流贡献、负荷分配"
            "或阻抗最短路。"
        ),
        nodes=tuple(sorted(nodes, key=lambda item: item.node_id)),
        edges=edges,
        diagnostics=_stable_diagnostics(local_diagnostics),
        roots=source_roots or ((target_key.stable_id,) if nodes else ()),
        metadata={
            "target_node_key": target_key.stable_id,
            "target_raw_id": target_key.raw_id,
            "trace_mode": mode_value,
            "path_count": len(paths),
            "source_resolution_summary": {
                "bus_reached_path_count": sum(path.source_bus is not None for path in paths),
                "interface_only_path_count": sum(path.source_bus is None for path in paths),
                "cross_feeder_path_count": sum(bool(getattr(path, "crossed_feeder_ids", ())) for path in paths),
                "station_mismatch_path_count": sum(getattr(path, "ownership_status", "") == "station_mismatch" for path in paths),
            },
            "source_resolution_scope": "materialized_trace_paths",
            "backup_path_count": len(backup_paths),
            "backup_evaluated_open_switch_count": getattr(
                trace_result, "backup_evaluated_open_switch_count", 0
            ),
            "suppressed_path_count": getattr(trace_result, "suppressed_path_count", 0),
            "reachable_source_anchor_count": getattr(
                trace_result, "reachable_source_anchor_count", len(source_roots)
            ),
            "reachable_source_anchors": tuple(
                anchor.connectivity_node_key.stable_id
                for anchor in getattr(trace_result, "source_anchors", ())
            ),
            "source_bus_count": len(source_bus_keys),
            "source_buses": tuple(
                {
                    "equipment_key": bus.equipment_key.stable_id,
                    "station_id": bus.station_id,
                    "name": bus.name,
                }
                for bus in getattr(trace_result, "source_buses", ())
            ),
            "unmaterialized_source_anchor_count": len(omitted_anchor_keys),
            "suppressed_path_counts_by_anchor": getattr(
                trace_result, "suppressed_path_counts_by_anchor", {}
            ),
            "trace_paths": tuple(
                {
                    "path_index": index,
                    "source_anchor": path.source_anchor.connectivity_node_key.stable_id,
                    "upstream_endpoint": path.node_keys[-1].stable_id if path.source_bus is None else None,
                    "source_endpoint_status": "located",
                    "source_station_ids": tuple(sorted({
                        nodes_by_key[key].station_id for key in path.node_keys
                        if key in nodes_by_key and nodes_by_key[key].station_id
                    })),
                    "source_status": path.source_status,
                    "ownership_status": path.ownership_status,
                    "display_label": path.display_label,
                    "expected_station_id": path.expected_station_id,
                    "actual_station_id": path.source_bus.station_id if path.source_bus else None,
                    "crossed_feeder_ids": path.crossed_feeder_ids,
                    "resolution_reason": path.resolution_reason,
                    "source_bus": (
                        path.source_bus.equipment_key.stable_id
                        if path.source_bus is not None
                        else None
                    ),
                    "node_keys": tuple(key.stable_id for key in path.node_keys),
                    "edge_ids": path.edge_ids,
                    "assumed_closed_switch_keys": tuple(
                        key.stable_id for key in path.assumed_closed_switch_keys
                    ),
                    "unknown_switch_keys": tuple(
                        key.stable_id for key in path.unknown_switch_keys
                    ),
                    "hop_count": path.hop_count,
                }
                for index, path in enumerate(paths, start=1)
            ),
            "backup_paths": tuple(
                {
                    "path_index": index,
                    "source_bus_key": path.source_bus_key.stable_id,
                    "tie_switch_key": path.tie_switch_key.stable_id,
                    "switches_to_close": tuple(
                        key.stable_id for key in path.switches_to_close
                    ),
                    "opposite_feeder_id": path.opposite_feeder_id,
                    "node_keys": tuple(key.stable_id for key in path.node_keys),
                    "edge_ids": path.edge_ids,
                    "hop_count": path.hop_count,
                }
                for index, path in enumerate(backup_paths, start=1)
            ),
            "claim_boundary": "topology_reachability_only",
            "coordinate_semantics": "non_geographical",
            "complete_topology": complete,
            "complete_current_node_count": len(complete_current_keys),
            "complete_current_edge_count": len(complete_current_edge_ids),
            "complete_backup_node_count": len(complete_backup_keys),
            "complete_backup_edge_count": len(complete_backup_edge_ids),
        },
        **_base(topology),
    )


__all__ = [
    "BayGroup",
    "BoundaryPort",
    "BusGroup",
    "DIAGRAM_SCHEMA_VERSION",
    "DISTRIBUTION_BUSBAR_TYPE_CODE",
    "DISTRIBUTION_TRANSFORMER_TYPE_CODE",
    "DiagramEdge",
    "DiagramNode",
    "DiagramSpec",
    "apply_visual_room_memberships",
    "DisplayGraph",
    "RoomGroup",
    "build_bus_bay_groups",
    "build_single_line_display_projection",
    "build_room_groups",
    "build_single_line_diagram",
    "build_station_overview_diagram",
    "build_supply_trace_diagram",
    "build_tie_relation_diagram",
    "resolve_target_node",
    "resolve_target_node_interactive",
]
