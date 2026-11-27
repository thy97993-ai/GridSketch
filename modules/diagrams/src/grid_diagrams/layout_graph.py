"""Coordinate-free hierarchical graph used by the feeder layout stage."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping

from .diagrams import DiagramEdge, DiagramNode, DisplayGraph


def _frozen_mapping(values: Mapping[str, object] | None) -> Mapping[str, object]:
    return MappingProxyType(dict(values or {}))


@dataclass(frozen=True)
class MacroPort:
    """One room-boundary connection exposed on a contracted room node.

    This object intentionally has no side, order, or coordinates.  Those are
    geometry decisions for the later layout algorithm.  Here it only preserves
    the reversible mapping from one macro endpoint to the original display edge.
    """

    port_id: str
    macro_node_id: str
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
                self.macro_node_id,
                self.room_id,
                self.internal_node_id,
                self.external_node_id,
                self.display_edge_id,
            )
        ):
            raise ValueError("macro ports require stable identity and endpoints")
        if self.internal_node_id == self.external_node_id:
            raise ValueError("macro ports must cross a room boundary")
        object.__setattr__(self, "evidence_edge_ids", tuple(self.evidence_edge_ids))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))


@dataclass(frozen=True)
class RoomMacroNode:
    """One distribution room contracted for feeder-level layout."""

    node_id: str
    room_id: str
    label: str
    member_node_ids: tuple[str, ...]
    internal_edge_ids: tuple[str, ...]
    bus_group_ids: tuple[str, ...]
    bay_group_ids: tuple[str, ...]
    ports: tuple[MacroPort, ...]
    unassigned_member_node_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.node_id or not self.room_id or not self.label:
            raise ValueError("room macro nodes require stable identity and label")
        for name in (
            "member_node_ids",
            "internal_edge_ids",
            "bus_group_ids",
            "bay_group_ids",
            "ports",
            "unassigned_member_node_ids",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.member_node_ids:
            raise ValueError("room macro nodes require at least one member")
        for name in (
            "member_node_ids",
            "internal_edge_ids",
            "bus_group_ids",
            "bay_group_ids",
        ):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"room macro node contains duplicate {name}")
        port_ids = [port.port_id for port in self.ports]
        if len(port_ids) != len(set(port_ids)):
            raise ValueError("room macro node contains duplicate ports")
        member_ids = set(self.member_node_ids)
        if any(
            port.macro_node_id != self.node_id
            or port.room_id != self.room_id
            or port.internal_node_id not in member_ids
            for port in self.ports
        ):
            raise ValueError("room macro node contains an invalid port")
        if set(self.unassigned_member_node_ids) - member_ids:
            raise ValueError("room macro node has an unknown unassigned member")


@dataclass(frozen=True)
class FeederLayoutEdge:
    """One non-internal display edge after room contraction."""

    edge_id: str
    source: str
    target: str
    display_edge_id: str
    kind: str
    display_edge_role: str = "unclassified"
    relation_role: str = "unassigned"
    route_scope: str = "unassigned"
    semantic_render_stage: str = "unassigned"
    source_port_id: str | None = None
    target_port_id: str | None = None
    evidence_edge_ids: tuple[str, ...] = ()
    source_row_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all((self.edge_id, self.source, self.target, self.display_edge_id)):
            raise ValueError("feeder layout edges require stable identity and endpoints")
        if self.source == self.target:
            raise ValueError("room-internal edges must not remain in the layout graph")
        if not all(
            (
                self.display_edge_role,
                self.relation_role,
                self.route_scope,
                self.semantic_render_stage,
            )
        ):
            raise ValueError("feeder layout edges require complete display semantics")
        object.__setattr__(self, "evidence_edge_ids", tuple(self.evidence_edge_ids))
        object.__setattr__(self, "source_row_ids", tuple(self.source_row_ids))


@dataclass(frozen=True)
class FeederLayoutGraph:
    """A reversible, coordinate-free room-contracted feeder graph."""

    projection_kind: str
    source_display_graph_id: str
    source_display_node_ids: tuple[str, ...]
    source_display_edge_ids: tuple[str, ...]
    atomic_nodes: tuple[DiagramNode, ...]
    room_macros: tuple[RoomMacroNode, ...]
    edges: tuple[FeederLayoutEdge, ...]
    roots: tuple[str, ...]
    member_to_macro: Mapping[str, str]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.projection_kind or not self.source_display_graph_id:
            raise ValueError("feeder layout graphs require projection identity")
        for name in (
            "source_display_node_ids",
            "source_display_edge_ids",
            "atomic_nodes",
            "room_macros",
            "edges",
            "roots",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(
            self, "member_to_macro", _frozen_mapping(self.member_to_macro)
        )
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

        atomic_ids = [node.node_id for node in self.atomic_nodes]
        macro_ids = [macro.node_id for macro in self.room_macros]
        layout_node_ids = atomic_ids + macro_ids
        if len(layout_node_ids) != len(set(layout_node_ids)):
            raise ValueError("feeder layout graph contains duplicate node IDs")
        known_layout_nodes = set(layout_node_ids)
        if any(
            edge.source not in known_layout_nodes
            or edge.target not in known_layout_nodes
            for edge in self.edges
        ):
            raise ValueError("feeder layout edge has a missing endpoint")
        edge_ids = [edge.edge_id for edge in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("feeder layout graph contains duplicate edge IDs")
        if any(root not in known_layout_nodes for root in self.roots):
            raise ValueError("feeder layout graph contains an unknown root")

        macro_by_id = {macro.node_id: macro for macro in self.room_macros}
        expected_mapping = {
            member_id: macro.node_id
            for macro in self.room_macros
            for member_id in macro.member_node_ids
        }
        if dict(self.member_to_macro) != expected_mapping:
            raise ValueError("member-to-macro mapping is incomplete or inconsistent")
        if set(atomic_ids) & set(expected_mapping):
            raise ValueError("a display node is both atomic and macro-contained")
        if set(atomic_ids) | set(expected_mapping) != set(
            self.source_display_node_ids
        ):
            raise ValueError("feeder layout graph does not cover every display node")

        internal_edge_ids = {
            edge_id
            for macro in self.room_macros
            for edge_id in macro.internal_edge_ids
        }
        retained_display_edge_ids = {edge.display_edge_id for edge in self.edges}
        if internal_edge_ids & retained_display_edge_ids:
            raise ValueError("room-internal edge also remains in feeder layout graph")
        if internal_edge_ids | retained_display_edge_ids != set(
            self.source_display_edge_ids
        ):
            raise ValueError("feeder layout graph does not cover every display edge")

        for edge in self.edges:
            for endpoint, port_id in (
                (edge.source, edge.source_port_id),
                (edge.target, edge.target_port_id),
            ):
                macro = macro_by_id.get(endpoint)
                if macro is None:
                    if port_id is not None:
                        raise ValueError("atomic layout endpoint cannot use a macro port")
                    continue
                matching_ports = [
                    port
                    for port in macro.ports
                    if port.port_id == port_id
                    and port.display_edge_id == edge.display_edge_id
                ]
                if len(matching_ports) != 1:
                    raise ValueError("macro layout endpoint lacks its boundary port")


@dataclass(frozen=True)
class SkeletonAnchor:
    """One feeder-level structural anchor retained between serial corridors."""

    node_id: str
    layout_node_kind: str
    roles: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.node_id or not self.layout_node_kind or not self.roles:
            raise ValueError("skeleton anchors require identity, kind, and roles")
        object.__setattr__(self, "roles", tuple(self.roles))
        if len(self.roles) != len(set(self.roles)):
            raise ValueError("skeleton anchor contains duplicate roles")


@dataclass(frozen=True)
class SerialCorridor:
    """A maximal ordered chain between two feeder structural anchors.

    Member nodes exclude the two anchors.  No coordinates or drawing direction
    are assigned here; the order only records topology from ``start`` to ``end``.
    """

    corridor_id: str
    start_anchor_id: str
    end_anchor_id: str
    member_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    display_edge_roles: tuple[str, ...] = ()
    relation_roles: tuple[str, ...] = ()
    route_scopes: tuple[str, ...] = ()
    semantic_render_stages: tuple[str, ...] = ()
    start_port_id: str | None = None
    end_port_id: str | None = None

    def __post_init__(self) -> None:
        if not all((self.corridor_id, self.start_anchor_id, self.end_anchor_id)):
            raise ValueError("serial corridors require stable identity and anchors")
        object.__setattr__(self, "member_node_ids", tuple(self.member_node_ids))
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        for name in (
            "display_edge_roles",
            "relation_roles",
            "route_scopes",
            "semantic_render_stages",
        ):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            if not values or len(values) != len(set(values)):
                raise ValueError(
                    "serial corridors require unique, non-empty semantic profiles"
                )
        if not self.edge_ids:
            raise ValueError("serial corridors require at least one layout edge")
        if len(self.member_node_ids) != len(set(self.member_node_ids)):
            raise ValueError("serial corridor contains duplicate member nodes")
        if len(self.edge_ids) != len(set(self.edge_ids)):
            raise ValueError("serial corridor contains duplicate layout edges")


@dataclass(frozen=True)
class FeederCrossLink:
    """One corridor excluded from the rooted tree to preserve a cycle/path."""

    cross_link_id: str
    corridor_id: str
    source_anchor_id: str
    target_anchor_id: str
    component_root_id: str
    reason: str

    def __post_init__(self) -> None:
        if not all(
            (
                self.cross_link_id,
                self.corridor_id,
                self.source_anchor_id,
                self.target_anchor_id,
                self.component_root_id,
                self.reason,
            )
        ):
            raise ValueError("feeder cross links require complete identity")


@dataclass(frozen=True)
class BranchGroup:
    """One side branch and its principal serial-corridor continuation."""

    branch_id: str
    component_root_id: str
    parent_anchor_id: str
    entry_corridor_id: str
    principal_corridor_ids: tuple[str, ...]
    child_branch_ids: tuple[str, ...]
    terminal_anchor_id: str
    depth: int

    def __post_init__(self) -> None:
        if not all(
            (
                self.branch_id,
                self.component_root_id,
                self.parent_anchor_id,
                self.entry_corridor_id,
                self.terminal_anchor_id,
            )
        ):
            raise ValueError("branch groups require stable identity and endpoints")
        object.__setattr__(
            self, "principal_corridor_ids", tuple(self.principal_corridor_ids)
        )
        object.__setattr__(self, "child_branch_ids", tuple(self.child_branch_ids))
        if not self.principal_corridor_ids:
            raise ValueError("branch groups require a principal corridor")
        if self.principal_corridor_ids[0] != self.entry_corridor_id:
            raise ValueError("branch entry must be the first principal corridor")
        if len(self.principal_corridor_ids) != len(
            set(self.principal_corridor_ids)
        ):
            raise ValueError("branch group repeats a principal corridor")
        if len(self.child_branch_ids) != len(set(self.child_branch_ids)):
            raise ValueError("branch group repeats a child branch")
        if self.depth < 1:
            raise ValueError("side-branch depth starts at one")


@dataclass(frozen=True)
class FeederSkeletonGraph:
    """Coordinate-free corridor/branch hierarchy derived from a layout graph."""

    projection_kind: str
    source_display_graph_id: str
    source_layout_node_ids: tuple[str, ...]
    source_layout_edge_ids: tuple[str, ...]
    anchors: tuple[SkeletonAnchor, ...]
    corridors: tuple[SerialCorridor, ...]
    branches: tuple[BranchGroup, ...]
    cross_links: tuple[FeederCrossLink, ...]
    component_roots: tuple[str, ...]
    backbone_corridor_ids_by_root: Mapping[str, tuple[str, ...]]
    node_to_corridor: Mapping[str, str]
    edge_to_corridor: Mapping[str, str]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.projection_kind or not self.source_display_graph_id:
            raise ValueError("feeder skeleton graphs require projection identity")
        for name in (
            "source_layout_node_ids",
            "source_layout_edge_ids",
            "anchors",
            "corridors",
            "branches",
            "cross_links",
            "component_roots",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(
            self,
            "backbone_corridor_ids_by_root",
            _frozen_mapping(self.backbone_corridor_ids_by_root),
        )
        object.__setattr__(
            self, "node_to_corridor", _frozen_mapping(self.node_to_corridor)
        )
        object.__setattr__(
            self, "edge_to_corridor", _frozen_mapping(self.edge_to_corridor)
        )
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

        source_nodes = set(self.source_layout_node_ids)
        source_edges = set(self.source_layout_edge_ids)
        anchor_ids = {anchor.node_id for anchor in self.anchors}
        corridor_by_id = {
            corridor.corridor_id: corridor for corridor in self.corridors
        }
        if len(anchor_ids) != len(self.anchors):
            raise ValueError("feeder skeleton graph contains duplicate anchors")
        if len(corridor_by_id) != len(self.corridors):
            raise ValueError("feeder skeleton graph contains duplicate corridors")
        if set(self.component_roots) - anchor_ids:
            raise ValueError("feeder skeleton graph has an unknown component root")

        corridor_member_ids = [
            node_id
            for corridor in self.corridors
            for node_id in corridor.member_node_ids
        ]
        if len(corridor_member_ids) != len(set(corridor_member_ids)):
            raise ValueError("a layout node belongs to multiple serial corridors")
        if anchor_ids & set(corridor_member_ids):
            raise ValueError("a skeleton anchor is also a corridor member")
        if anchor_ids | set(corridor_member_ids) != source_nodes:
            raise ValueError("feeder skeleton graph does not cover every layout node")
        if dict(self.node_to_corridor) != {
            node_id: corridor.corridor_id
            for corridor in self.corridors
            for node_id in corridor.member_node_ids
        }:
            raise ValueError("node-to-corridor mapping is inconsistent")

        corridor_edge_ids = [
            edge_id for corridor in self.corridors for edge_id in corridor.edge_ids
        ]
        if len(corridor_edge_ids) != len(set(corridor_edge_ids)):
            raise ValueError("a layout edge belongs to multiple serial corridors")
        if set(corridor_edge_ids) != source_edges:
            raise ValueError("feeder skeleton graph does not cover every layout edge")
        if dict(self.edge_to_corridor) != {
            edge_id: corridor.corridor_id
            for corridor in self.corridors
            for edge_id in corridor.edge_ids
        }:
            raise ValueError("edge-to-corridor mapping is inconsistent")
        if any(
            corridor.start_anchor_id not in anchor_ids
            or corridor.end_anchor_id not in anchor_ids
            for corridor in self.corridors
        ):
            raise ValueError("serial corridor references an unknown anchor")

        branch_by_id = {branch.branch_id: branch for branch in self.branches}
        cross_corridor_ids = [link.corridor_id for link in self.cross_links]
        backbone_corridor_ids = [
            corridor_id
            for corridor_ids in self.backbone_corridor_ids_by_root.values()
            for corridor_id in corridor_ids
        ]
        branch_corridor_ids = [
            corridor_id
            for branch in self.branches
            for corridor_id in branch.principal_corridor_ids
        ]
        classified_corridors = (
            backbone_corridor_ids + branch_corridor_ids + cross_corridor_ids
        )
        if len(classified_corridors) != len(set(classified_corridors)):
            raise ValueError("a serial corridor has multiple skeleton roles")
        if set(classified_corridors) != set(corridor_by_id):
            raise ValueError("every serial corridor needs one skeleton role")
        if set(self.backbone_corridor_ids_by_root) != set(self.component_roots):
            raise ValueError("component backbones do not match component roots")
        if any(
            branch.parent_anchor_id not in anchor_ids
            or branch.terminal_anchor_id not in anchor_ids
            or set(branch.child_branch_ids) - set(branch_by_id)
            for branch in self.branches
        ):
            raise ValueError("branch group references an unknown skeleton object")
        if any(
            link.corridor_id not in corridor_by_id
            or link.source_anchor_id
            != corridor_by_id[link.corridor_id].start_anchor_id
            or link.target_anchor_id
            != corridor_by_id[link.corridor_id].end_anchor_id
            for link in self.cross_links
        ):
            raise ValueError("cross link does not match its serial corridor")


def _macro_node_id(room_id: str) -> str:
    return f"derived:room_macro:{room_id}"


def build_feeder_layout_graph(display_graph: DisplayGraph) -> FeederLayoutGraph:
    """Contract room members while preserving every crossing edge and mapping."""

    member_to_macro: dict[str, str] = {}
    room_macros: list[RoomMacroNode] = []
    port_lookup: dict[tuple[str, str, str], MacroPort] = {}
    for room_group in display_graph.room_groups:
        macro_node_id = _macro_node_id(room_group.room_id)
        ports: list[MacroPort] = []
        for boundary_port in room_group.boundary_ports:
            macro_port = MacroPort(
                port_id=boundary_port.port_id,
                macro_node_id=macro_node_id,
                room_id=room_group.room_id,
                internal_node_id=boundary_port.internal_node_id,
                external_node_id=boundary_port.external_node_id,
                display_edge_id=boundary_port.display_edge_id,
                connectivity_node_key=boundary_port.connectivity_node_key,
                evidence_edge_ids=boundary_port.evidence_edge_ids,
                source_row_ids=boundary_port.source_row_ids,
            )
            key = (
                room_group.room_id,
                boundary_port.display_edge_id,
                boundary_port.internal_node_id,
            )
            if key in port_lookup:
                raise ValueError("room contraction found a duplicate boundary port")
            port_lookup[key] = macro_port
            ports.append(macro_port)

        member_node_ids = tuple(
            sorted(node.node_id for node in room_group.members)
        )
        for member_node_id in member_node_ids:
            if member_node_id in member_to_macro:
                raise ValueError("a display node belongs to multiple room macros")
            member_to_macro[member_node_id] = macro_node_id
        room_macros.append(
            RoomMacroNode(
                node_id=macro_node_id,
                room_id=room_group.room_id,
                label=f"站房 {room_group.room_id}",
                member_node_ids=member_node_ids,
                internal_edge_ids=tuple(
                    sorted(edge.edge_id for edge in room_group.internal_edges)
                ),
                bus_group_ids=tuple(
                    sorted(group.bus_group_id for group in room_group.bus_groups)
                ),
                bay_group_ids=tuple(
                    sorted(group.bay_id for group in room_group.bay_groups)
                ),
                ports=tuple(sorted(ports, key=lambda port: port.port_id)),
                unassigned_member_node_ids=room_group.unassigned_member_node_ids,
            )
        )

    atomic_nodes = tuple(
        sorted(
            (
                node
                for node in display_graph.nodes
                if node.node_id not in member_to_macro
            ),
            key=lambda node: node.node_id,
        )
    )
    node_room = {
        member_id: macro.room_id
        for macro in room_macros
        for member_id in macro.member_node_ids
    }
    layout_edges: list[FeederLayoutEdge] = []
    for edge in display_graph.edges:
        source_macro = member_to_macro.get(edge.source)
        target_macro = member_to_macro.get(edge.target)
        if source_macro is not None and source_macro == target_macro:
            continue

        source_port_id = None
        if source_macro is not None:
            source_port = port_lookup.get(
                (node_room[edge.source], edge.edge_id, edge.source)
            )
            if source_port is None:
                raise ValueError("contracted source endpoint lacks a boundary port")
            source_port_id = source_port.port_id
        target_port_id = None
        if target_macro is not None:
            target_port = port_lookup.get(
                (node_room[edge.target], edge.edge_id, edge.target)
            )
            if target_port is None:
                raise ValueError("contracted target endpoint lacks a boundary port")
            target_port_id = target_port.port_id

        layout_edges.append(
            FeederLayoutEdge(
                edge_id=edge.edge_id,
                source=source_macro or edge.source,
                target=target_macro or edge.target,
                display_edge_id=edge.edge_id,
                kind=edge.kind,
                display_edge_role=str(
                    edge.attributes.get("display_edge_role", "unclassified")
                ),
                relation_role=str(
                    edge.attributes.get("relation_role", "unassigned")
                ),
                route_scope=str(edge.attributes.get("route_scope", "unassigned")),
                semantic_render_stage=str(
                    edge.attributes.get("semantic_render_stage", "unassigned")
                ),
                source_port_id=source_port_id,
                target_port_id=target_port_id,
                evidence_edge_ids=edge.evidence_edge_ids,
                source_row_ids=edge.source_row_ids,
            )
        )

    room_macros_tuple = tuple(
        sorted(room_macros, key=lambda macro: macro.node_id)
    )
    layout_edges_tuple = tuple(
        sorted(layout_edges, key=lambda edge: edge.edge_id)
    )
    contracted_roots = tuple(
        dict.fromkeys(
            member_to_macro.get(root, root)
            for root in display_graph.roots
        )
    )
    return FeederLayoutGraph(
        projection_kind="feeder_room_macro",
        source_display_graph_id=display_graph.source_diagram_id,
        source_display_node_ids=tuple(
            sorted(node.node_id for node in display_graph.nodes)
        ),
        source_display_edge_ids=tuple(
            sorted(edge.edge_id for edge in display_graph.edges)
        ),
        atomic_nodes=atomic_nodes,
        room_macros=room_macros_tuple,
        edges=layout_edges_tuple,
        roots=contracted_roots,
        member_to_macro=member_to_macro,
        metadata={
            "source_projection_kind": display_graph.projection_kind,
            "coordinate_semantics": "not_assigned",
            "used_for_geometric_layout": False,
            "source_display_node_count": len(display_graph.nodes),
            "source_display_edge_count": len(display_graph.edges),
            "room_macro_count": len(room_macros_tuple),
            "macro_member_count": len(member_to_macro),
            "macro_internal_edge_count": sum(
                len(macro.internal_edge_ids) for macro in room_macros_tuple
            ),
            "macro_port_count": sum(
                len(macro.ports) for macro in room_macros_tuple
            ),
            "atomic_node_count": len(atomic_nodes),
            "layout_node_count": len(atomic_nodes) + len(room_macros_tuple),
            "layout_edge_count": len(layout_edges_tuple),
            "node_count_reduction": len(display_graph.nodes)
            - len(atomic_nodes)
            - len(room_macros_tuple),
            "edge_count_reduction": len(display_graph.edges)
            - len(layout_edges_tuple),
        },
    )


def _other_endpoint(edge: FeederLayoutEdge, node_id: str) -> str:
    if edge.source == node_id:
        return edge.target
    if edge.target == node_id:
        return edge.source
    raise ValueError("layout edge is not incident to the requested node")


def _endpoint_port(edge: FeederLayoutEdge, node_id: str) -> str | None:
    if edge.source == node_id:
        return edge.source_port_id
    if edge.target == node_id:
        return edge.target_port_id
    raise ValueError("layout edge is not incident to the requested node")


def _reverse_corridor(corridor: SerialCorridor) -> SerialCorridor:
    return SerialCorridor(
        corridor_id=corridor.corridor_id,
        start_anchor_id=corridor.end_anchor_id,
        end_anchor_id=corridor.start_anchor_id,
        member_node_ids=tuple(reversed(corridor.member_node_ids)),
        edge_ids=tuple(reversed(corridor.edge_ids)),
        display_edge_roles=corridor.display_edge_roles,
        relation_roles=corridor.relation_roles,
        route_scopes=corridor.route_scopes,
        semantic_render_stages=corridor.semantic_render_stages,
        start_port_id=corridor.end_port_id,
        end_port_id=corridor.start_port_id,
    )


def build_feeder_skeleton_graph(
    layout_graph: FeederLayoutGraph,
    *,
    semantic_anchor_node_ids: Iterable[str] = (),
) -> FeederSkeletonGraph:
    """Extract maximal serial corridors and rooted branch hierarchy.

    The decomposition uses topology only.  Room macros, roots, endpoints, and
    junctions remain anchors; every unambiguous degree-two node becomes an
    ordered corridor member.  A deterministic rooted spanning forest supplies
    the main-backbone/side-branch relation, while every non-tree corridor is
    retained explicitly as a cross link instead of being forced into a tree.
    """

    atomic_by_id = {node.node_id: node for node in layout_graph.atomic_nodes}
    macro_by_id = {macro.node_id: macro for macro in layout_graph.room_macros}
    layout_node_ids = set(atomic_by_id) | set(macro_by_id)
    semantic_anchor_ids = set(semantic_anchor_node_ids)
    unknown_semantic_anchors = semantic_anchor_ids - layout_node_ids
    if unknown_semantic_anchors:
        raise ValueError("semantic anchor is not present in the feeder layout graph")

    edge_by_id = {edge.edge_id: edge for edge in layout_graph.edges}
    adjacency: dict[str, list[tuple[str, str]]] = {
        node_id: [] for node_id in layout_node_ids
    }
    for edge in layout_graph.edges:
        adjacency[edge.source].append((edge.edge_id, edge.target))
        adjacency[edge.target].append((edge.edge_id, edge.source))
    for entries in adjacency.values():
        entries.sort()

    components: list[tuple[str, ...]] = []
    unseen = set(layout_node_ids)
    while unseen:
        seed = min(unseen)
        pending = [seed]
        component: set[str] = set()
        while pending:
            node_id = pending.pop()
            if node_id in component:
                continue
            component.add(node_id)
            pending.extend(
                neighbor
                for _, neighbor in adjacency[node_id]
                if neighbor not in component
            )
        unseen -= component
        components.append(tuple(sorted(component)))
    components.sort(key=lambda values: values[0])

    semantic_transition_ids = {
        node_id
        for node_id, entries in adjacency.items()
        if len(
            {
                (
                    edge_by_id[edge_id].display_edge_role,
                    edge_by_id[edge_id].relation_role,
                    edge_by_id[edge_id].route_scope,
                    edge_by_id[edge_id].semantic_render_stage,
                )
                for edge_id, _ in entries
            }
        )
        > 1
    }
    anchor_ids = (
        set(layout_graph.roots)
        | set(macro_by_id)
        | semantic_anchor_ids
        | semantic_transition_ids
    )
    for node_id, entries in adjacency.items():
        unique_neighbors = {neighbor for _, neighbor in entries}
        if len(entries) != 2 or len(unique_neighbors) != 2:
            anchor_ids.add(node_id)

    cycle_break_ids: set[str] = set()
    for component in components:
        if not anchor_ids.intersection(component):
            cycle_break = component[0]
            anchor_ids.add(cycle_break)
            cycle_break_ids.add(cycle_break)

    component_roots: list[str] = []
    root_by_node: dict[str, str] = {}
    layout_root_ids = set(layout_graph.roots)
    for component in components:
        component_set = set(component)
        source_roots = sorted(component_set & layout_root_ids)
        room_roots = sorted(component_set & set(macro_by_id))
        component_root = (
            source_roots[0]
            if source_roots
            else room_roots[0]
            if room_roots
            else min(component_set & anchor_ids)
        )
        component_roots.append(component_root)
        for node_id in component:
            root_by_node[node_id] = component_root

    anchors: list[SkeletonAnchor] = []
    component_root_ids = set(component_roots)
    for node_id in sorted(anchor_ids):
        entries = adjacency[node_id]
        neighbor_count = len({neighbor for _, neighbor in entries})
        roles: set[str] = set()
        if node_id in layout_root_ids:
            roles.add("source_root")
        if node_id in component_root_ids:
            roles.add("component_root")
        if node_id in macro_by_id:
            roles.add("room_macro")
        if node_id in semantic_anchor_ids:
            roles.add("semantic_anchor")
        if node_id in semantic_transition_ids:
            roles.add("semantic_transition")
        if node_id in cycle_break_ids:
            roles.add("cycle_break")
        if not entries:
            roles.add("isolated")
        elif len(entries) == 1:
            roles.add("endpoint")
        elif len(entries) >= 3 or neighbor_count >= 3:
            roles.add("branch_point")
        if len(entries) != neighbor_count:
            roles.add("parallel_connection")
        anchors.append(
            SkeletonAnchor(
                node_id=node_id,
                layout_node_kind=(
                    "room_macro" if node_id in macro_by_id else atomic_by_id[node_id].kind
                ),
                roles=tuple(sorted(roles)),
            )
        )

    visited_edge_ids: set[str] = set()
    raw_corridors: list[
        tuple[str, str, tuple[str, ...], tuple[str, ...], str | None, str | None]
    ] = []
    for start_anchor_id in sorted(anchor_ids):
        for first_edge_id, first_neighbor in adjacency[start_anchor_id]:
            if first_edge_id in visited_edge_ids:
                continue
            visited_edge_ids.add(first_edge_id)
            member_node_ids: list[str] = []
            ordered_edge_ids = [first_edge_id]
            previous_edge_id = first_edge_id
            current_node_id = first_neighbor
            while current_node_id not in anchor_ids:
                member_node_ids.append(current_node_id)
                next_entries = [
                    entry
                    for entry in adjacency[current_node_id]
                    if entry[0] != previous_edge_id
                ]
                if len(next_entries) != 1:
                    raise ValueError("non-anchor corridor node is not unambiguous")
                next_edge_id, next_node_id = next_entries[0]
                if next_edge_id in visited_edge_ids:
                    raise ValueError("serial corridor traversal reused a layout edge")
                visited_edge_ids.add(next_edge_id)
                ordered_edge_ids.append(next_edge_id)
                previous_edge_id = next_edge_id
                current_node_id = next_node_id

            first_edge = edge_by_id[ordered_edge_ids[0]]
            last_edge = edge_by_id[ordered_edge_ids[-1]]
            raw_corridors.append(
                (
                    start_anchor_id,
                    current_node_id,
                    tuple(member_node_ids),
                    tuple(ordered_edge_ids),
                    _endpoint_port(first_edge, start_anchor_id),
                    _endpoint_port(last_edge, current_node_id),
                )
            )
    if visited_edge_ids != set(edge_by_id):
        raise ValueError("serial corridor extraction did not cover every layout edge")

    raw_corridors.sort(
        key=lambda values: (
            min(values[0], values[1]),
            max(values[0], values[1]),
            values[3],
        )
    )
    corridors = [
        SerialCorridor(
            corridor_id=f"derived:serial_corridor:{index:06d}",
            start_anchor_id=start_anchor_id,
            end_anchor_id=end_anchor_id,
            member_node_ids=member_node_ids,
            edge_ids=edge_ids,
            display_edge_roles=tuple(
                sorted({edge_by_id[edge_id].display_edge_role for edge_id in edge_ids})
            ),
            relation_roles=tuple(
                sorted({edge_by_id[edge_id].relation_role for edge_id in edge_ids})
            ),
            route_scopes=tuple(
                sorted({edge_by_id[edge_id].route_scope for edge_id in edge_ids})
            ),
            semantic_render_stages=tuple(
                sorted(
                    {
                        edge_by_id[edge_id].semantic_render_stage
                        for edge_id in edge_ids
                    }
                )
            ),
            start_port_id=start_port_id,
            end_port_id=end_port_id,
        )
        for index, (
            start_anchor_id,
            end_anchor_id,
            member_node_ids,
            edge_ids,
            start_port_id,
            end_port_id,
        ) in enumerate(raw_corridors, start=1)
    ]

    corridor_by_id = {corridor.corridor_id: corridor for corridor in corridors}
    corridor_adjacency: dict[str, list[tuple[str, str]]] = {
        anchor_id: [] for anchor_id in anchor_ids
    }
    for corridor in corridors:
        corridor_adjacency[corridor.start_anchor_id].append(
            (corridor.corridor_id, corridor.end_anchor_id)
        )
        corridor_adjacency[corridor.end_anchor_id].append(
            (corridor.corridor_id, corridor.start_anchor_id)
        )
    for entries in corridor_adjacency.values():
        entries.sort()

    tree_corridor_ids: set[str] = set()
    cross_corridor_ids: set[str] = set()
    parent_anchor: dict[str, str | None] = {}
    parent_corridor: dict[str, str] = {}
    anchor_depth: dict[str, int] = {}
    children_by_anchor: dict[str, list[str]] = {
        anchor_id: [] for anchor_id in anchor_ids
    }
    for component_root in component_roots:
        parent_anchor[component_root] = None
        anchor_depth[component_root] = 0
        pending: deque[str] = deque((component_root,))
        while pending:
            current_anchor = pending.popleft()
            for corridor_id, other_anchor in corridor_adjacency[current_anchor]:
                if corridor_id in tree_corridor_ids:
                    continue
                if other_anchor == current_anchor:
                    cross_corridor_ids.add(corridor_id)
                    continue
                if other_anchor not in parent_anchor:
                    tree_corridor_ids.add(corridor_id)
                    parent_anchor[other_anchor] = current_anchor
                    parent_corridor[other_anchor] = corridor_id
                    anchor_depth[other_anchor] = anchor_depth[current_anchor] + 1
                    children_by_anchor[current_anchor].append(corridor_id)
                    pending.append(other_anchor)
                else:
                    cross_corridor_ids.add(corridor_id)

    oriented_corridors: dict[str, SerialCorridor] = {}
    child_anchor_by_corridor: dict[str, str] = {}
    for corridor in corridors:
        if corridor.corridor_id in tree_corridor_ids:
            if parent_anchor.get(corridor.end_anchor_id) == corridor.start_anchor_id:
                oriented = corridor
            elif parent_anchor.get(corridor.start_anchor_id) == corridor.end_anchor_id:
                oriented = _reverse_corridor(corridor)
            else:
                raise ValueError("tree corridor is inconsistent with its rooted parent")
            child_anchor_by_corridor[corridor.corridor_id] = oriented.end_anchor_id
        elif corridor.start_anchor_id > corridor.end_anchor_id:
            oriented = _reverse_corridor(corridor)
        else:
            oriented = corridor
        oriented_corridors[corridor.corridor_id] = oriented
    corridors = [oriented_corridors[corridor.corridor_id] for corridor in corridors]

    subtree_weight = {anchor_id: 1 for anchor_id in anchor_ids}
    for anchor_id in sorted(anchor_ids, key=lambda value: anchor_depth[value], reverse=True):
        subtree_weight[anchor_id] += sum(
            len(oriented_corridors[corridor_id].member_node_ids)
            + subtree_weight[child_anchor_by_corridor[corridor_id]]
            for corridor_id in children_by_anchor[anchor_id]
        )
    primary_corridor_by_anchor: dict[str, str] = {}
    for anchor_id, child_corridor_ids in children_by_anchor.items():
        if child_corridor_ids:
            primary_corridor_by_anchor[anchor_id] = min(
                child_corridor_ids,
                key=lambda corridor_id: (
                    -(
                        len(oriented_corridors[corridor_id].member_node_ids)
                        + subtree_weight[child_anchor_by_corridor[corridor_id]]
                    ),
                    corridor_id,
                ),
            )

    branches: list[BranchGroup] = []

    def build_branch(
        parent_anchor_id: str,
        entry_corridor_id: str,
        depth: int,
    ) -> str:
        principal_corridor_ids = [entry_corridor_id]
        current_anchor_id = child_anchor_by_corridor[entry_corridor_id]
        child_branch_ids: list[str] = []
        while True:
            primary_corridor_id = primary_corridor_by_anchor.get(current_anchor_id)
            for child_corridor_id in sorted(children_by_anchor[current_anchor_id]):
                if child_corridor_id != primary_corridor_id:
                    child_branch_ids.append(
                        build_branch(current_anchor_id, child_corridor_id, depth + 1)
                    )
            if primary_corridor_id is None:
                break
            principal_corridor_ids.append(primary_corridor_id)
            current_anchor_id = child_anchor_by_corridor[primary_corridor_id]

        branch_id = f"derived:branch:{entry_corridor_id.rsplit(':', 1)[-1]}"
        branches.append(
            BranchGroup(
                branch_id=branch_id,
                component_root_id=root_by_node[parent_anchor_id],
                parent_anchor_id=parent_anchor_id,
                entry_corridor_id=entry_corridor_id,
                principal_corridor_ids=tuple(principal_corridor_ids),
                child_branch_ids=tuple(sorted(child_branch_ids)),
                terminal_anchor_id=current_anchor_id,
                depth=depth,
            )
        )
        return branch_id

    backbone_corridor_ids_by_root: dict[str, tuple[str, ...]] = {}
    for component_root in component_roots:
        backbone_corridor_ids: list[str] = []
        current_anchor_id = component_root
        while True:
            primary_corridor_id = primary_corridor_by_anchor.get(current_anchor_id)
            for child_corridor_id in sorted(children_by_anchor[current_anchor_id]):
                if child_corridor_id != primary_corridor_id:
                    build_branch(current_anchor_id, child_corridor_id, 1)
            if primary_corridor_id is None:
                break
            backbone_corridor_ids.append(primary_corridor_id)
            current_anchor_id = child_anchor_by_corridor[primary_corridor_id]
        backbone_corridor_ids_by_root[component_root] = tuple(
            backbone_corridor_ids
        )

    cross_links = tuple(
        FeederCrossLink(
            cross_link_id=(
                "derived:cross_link:"
                f"{corridor_id.rsplit(':', 1)[-1]}"
            ),
            corridor_id=corridor_id,
            source_anchor_id=oriented_corridors[corridor_id].start_anchor_id,
            target_anchor_id=oriented_corridors[corridor_id].end_anchor_id,
            component_root_id=root_by_node[
                oriented_corridors[corridor_id].start_anchor_id
            ],
            reason=(
                "self_loop_cycle"
                if oriented_corridors[corridor_id].start_anchor_id
                == oriented_corridors[corridor_id].end_anchor_id
                else "cycle_or_parallel_path"
            ),
        )
        for corridor_id in sorted(cross_corridor_ids)
    )
    corridors_tuple = tuple(sorted(corridors, key=lambda value: value.corridor_id))
    branches_tuple = tuple(sorted(branches, key=lambda value: value.branch_id))
    anchor_role_counts = Counter(
        role for anchor in anchors for role in anchor.roles
    )
    skeleton = FeederSkeletonGraph(
        projection_kind="feeder_corridor_branch_skeleton",
        source_display_graph_id=layout_graph.source_display_graph_id,
        source_layout_node_ids=tuple(sorted(layout_node_ids)),
        source_layout_edge_ids=tuple(sorted(edge_by_id)),
        anchors=tuple(anchors),
        corridors=corridors_tuple,
        branches=branches_tuple,
        cross_links=cross_links,
        component_roots=tuple(component_roots),
        backbone_corridor_ids_by_root=backbone_corridor_ids_by_root,
        node_to_corridor={
            node_id: corridor.corridor_id
            for corridor in corridors_tuple
            for node_id in corridor.member_node_ids
        },
        edge_to_corridor={
            edge_id: corridor.corridor_id
            for corridor in corridors_tuple
            for edge_id in corridor.edge_ids
        },
        metadata={
            "source_projection_kind": layout_graph.projection_kind,
            "coordinate_semantics": "not_assigned",
            "used_for_geometric_layout": False,
            "component_count": len(components),
            "disconnected_component_count": max(0, len(components) - 1),
            "anchor_count": len(anchors),
            "anchor_role_counts": dict(sorted(anchor_role_counts.items())),
            "serial_corridor_count": len(corridors_tuple),
            "corridor_member_node_count": sum(
                len(corridor.member_node_ids) for corridor in corridors_tuple
            ),
            "backbone_corridor_count": sum(
                len(values) for values in backbone_corridor_ids_by_root.values()
            ),
            "branch_count": len(branches_tuple),
            "cross_link_count": len(cross_links),
        },
    )
    validation = validate_feeder_skeleton_graph(layout_graph, skeleton)
    return FeederSkeletonGraph(
        projection_kind=skeleton.projection_kind,
        source_display_graph_id=skeleton.source_display_graph_id,
        source_layout_node_ids=skeleton.source_layout_node_ids,
        source_layout_edge_ids=skeleton.source_layout_edge_ids,
        anchors=skeleton.anchors,
        corridors=skeleton.corridors,
        branches=skeleton.branches,
        cross_links=skeleton.cross_links,
        component_roots=skeleton.component_roots,
        backbone_corridor_ids_by_root=skeleton.backbone_corridor_ids_by_root,
        node_to_corridor=skeleton.node_to_corridor,
        edge_to_corridor=skeleton.edge_to_corridor,
        metadata={**skeleton.metadata, "validation": validation},
    )


def validate_feeder_skeleton_graph(
    layout_graph: FeederLayoutGraph,
    skeleton: FeederSkeletonGraph,
) -> Mapping[str, object]:
    """Return a compact acceptance report for the coordinate-free hierarchy.

    The graph constructors already reject invalid coverage.  This report makes
    those guarantees observable in saved debugging artifacts and additionally
    proves that display-edge semantics survive room contraction and corridor
    extraction without introducing geometric decisions.
    """

    layout_node_ids = {
        *(node.node_id for node in layout_graph.atomic_nodes),
        *(macro.node_id for macro in layout_graph.room_macros),
    }
    covered_node_ids = {
        *(anchor.node_id for anchor in skeleton.anchors),
        *(
            node_id
            for corridor in skeleton.corridors
            for node_id in corridor.member_node_ids
        ),
    }
    layout_edge_by_id = {edge.edge_id: edge for edge in layout_graph.edges}
    covered_edge_ids = {
        edge_id for corridor in skeleton.corridors for edge_id in corridor.edge_ids
    }

    backbone_corridor_ids = {
        corridor_id
        for corridor_ids in skeleton.backbone_corridor_ids_by_root.values()
        for corridor_id in corridor_ids
    }
    branch_corridor_ids = {
        corridor_id
        for branch in skeleton.branches
        for corridor_id in branch.principal_corridor_ids
    }
    cross_link_corridor_ids = {link.corridor_id for link in skeleton.cross_links}
    classified_corridor_ids = (
        backbone_corridor_ids | branch_corridor_ids | cross_link_corridor_ids
    )
    corridor_ids = {corridor.corridor_id for corridor in skeleton.corridors}
    classification_overlap_count = (
        len(backbone_corridor_ids)
        + len(branch_corridor_ids)
        + len(cross_link_corridor_ids)
        - len(classified_corridor_ids)
    )

    semantic_traceability_violations: list[str] = []
    mixed_semantic_corridor_ids: list[str] = []
    for corridor in skeleton.corridors:
        source_edges = [layout_edge_by_id[edge_id] for edge_id in corridor.edge_ids]
        expected_profiles = (
            tuple(sorted({edge.display_edge_role for edge in source_edges})),
            tuple(sorted({edge.relation_role for edge in source_edges})),
            tuple(sorted({edge.route_scope for edge in source_edges})),
            tuple(sorted({edge.semantic_render_stage for edge in source_edges})),
        )
        actual_profiles = (
            corridor.display_edge_roles,
            corridor.relation_roles,
            corridor.route_scopes,
            corridor.semantic_render_stages,
        )
        if actual_profiles != expected_profiles:
            semantic_traceability_violations.append(corridor.corridor_id)
        if any(len(values) > 1 for values in actual_profiles):
            mixed_semantic_corridor_ids.append(corridor.corridor_id)

    coordinate_field_names = {
        "x",
        "y",
        "position",
        "positions",
        "point",
        "points",
        "bounds",
        "bbox",
        "width",
        "height",
        "orientation",
        "direction",
    }
    hierarchy_types = (
        FeederLayoutEdge,
        RoomMacroNode,
        SkeletonAnchor,
        SerialCorridor,
        BranchGroup,
        FeederCrossLink,
    )
    coordinate_fields_present = sorted(
        {
            field_name
            for hierarchy_type in hierarchy_types
            for field_name in hierarchy_type.__dataclass_fields__
            if field_name in coordinate_field_names
        }
    )
    coordinate_free = bool(
        layout_graph.metadata.get("coordinate_semantics") == "not_assigned"
        and not layout_graph.metadata.get("used_for_geometric_layout", False)
        and skeleton.metadata.get("coordinate_semantics") == "not_assigned"
        and not skeleton.metadata.get("used_for_geometric_layout", False)
        and not coordinate_fields_present
    )
    node_coverage_exact = covered_node_ids == layout_node_ids
    edge_coverage_exact = covered_edge_ids == set(layout_edge_by_id)
    corridor_role_partition_exact = bool(
        classified_corridor_ids == corridor_ids
        and classification_overlap_count == 0
    )
    semantic_traceability_exact = not semantic_traceability_violations
    passed = bool(
        coordinate_free
        and node_coverage_exact
        and edge_coverage_exact
        and corridor_role_partition_exact
        and semantic_traceability_exact
    )
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "coordinate_free": coordinate_free,
        "coordinate_fields_present": coordinate_fields_present,
        "node_coverage_exact": node_coverage_exact,
        "edge_coverage_exact": edge_coverage_exact,
        "corridor_role_partition_exact": corridor_role_partition_exact,
        "semantic_traceability_exact": semantic_traceability_exact,
        "source_layout_node_count": len(layout_node_ids),
        "covered_layout_node_count": len(covered_node_ids),
        "source_layout_edge_count": len(layout_edge_by_id),
        "covered_layout_edge_count": len(covered_edge_ids),
        "classified_corridor_count": len(classified_corridor_ids),
        "classification_overlap_count": classification_overlap_count,
        "semantic_traceability_violation_count": len(
            semantic_traceability_violations
        ),
        "semantic_traceability_violation_ids": tuple(
            semantic_traceability_violations
        ),
        "mixed_semantic_corridor_count": len(mixed_semantic_corridor_ids),
        "mixed_semantic_corridor_ids": tuple(mixed_semantic_corridor_ids),
        "display_edge_role_counts": dict(
            sorted(Counter(edge.display_edge_role for edge in layout_graph.edges).items())
        ),
        "relation_role_counts": dict(
            sorted(Counter(edge.relation_role for edge in layout_graph.edges).items())
        ),
        "route_scope_counts": dict(
            sorted(Counter(edge.route_scope for edge in layout_graph.edges).items())
        ),
        "semantic_render_stage_counts": dict(
            sorted(
                Counter(
                    edge.semantic_render_stage for edge in layout_graph.edges
                ).items()
            )
        ),
    }


__all__ = [
    "BranchGroup",
    "FeederCrossLink",
    "FeederLayoutEdge",
    "FeederLayoutGraph",
    "FeederSkeletonGraph",
    "MacroPort",
    "RoomMacroNode",
    "SerialCorridor",
    "SkeletonAnchor",
    "build_feeder_layout_graph",
    "build_feeder_skeleton_graph",
    "validate_feeder_skeleton_graph",
]
