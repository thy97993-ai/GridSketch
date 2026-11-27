"""Deterministic, coordinate-free strip planning for feeder skeletons."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .layout_graph import (
    BranchGroup,
    FeederCrossLink,
    FeederLayoutGraph,
    FeederSkeletonGraph,
    SerialCorridor,
)


_TREE_ROLES = frozenset({"root", "branch"})


def _frozen_mapping(values: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(dict(sorted(values.items())))


@dataclass(frozen=True)
class FeederBandStrip:
    """One ordered topology strip before any coordinates are assigned."""

    strip_id: str
    component_root_id: str
    role: str
    parent_node_id: str | None
    node_ids: tuple[str, ...]
    corridor_ids: tuple[str, ...]
    depth: int
    min_descendant_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        object.__setattr__(self, "corridor_ids", tuple(self.corridor_ids))
        if not self.strip_id or not self.component_root_id:
            raise ValueError("feeder band strips require stable identity")
        if self.role not in _TREE_ROLES | {"cross_link"}:
            raise ValueError(f"unknown feeder band strip role: {self.role!r}")
        if not self.node_ids:
            raise ValueError("feeder band strips require at least one owned node")
        if len(self.node_ids) != len(set(self.node_ids)):
            raise ValueError("a feeder band strip repeats an owned node")
        if len(self.corridor_ids) != len(set(self.corridor_ids)):
            raise ValueError("a feeder band strip repeats a corridor")
        if self.depth < 0 or (self.role == "branch" and self.depth < 1):
            raise ValueError("feeder band strip depth is inconsistent with its role")
        if self.role == "branch" and not self.parent_node_id:
            raise ValueError("branch strips require an attachment parent")
        if self.role != "branch" and self.parent_node_id is not None:
            raise ValueError("only branch strips use an attachment parent")
        if not self.min_descendant_id:
            raise ValueError("feeder band strips require a deterministic descendant key")


@dataclass(frozen=True)
class FeederBandPlan:
    """Immutable strip ownership plan for one feeder layout projection."""

    source_display_graph_id: str
    strips: tuple[FeederBandStrip, ...]
    node_to_strip: Mapping[str, str]
    tree_strip_ids_by_component: Mapping[str, tuple[str, ...]]
    cross_link_strip_ids: tuple[str, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "strips", tuple(self.strips))
        object.__setattr__(
            self,
            "node_to_strip",
            MappingProxyType(dict(sorted(self.node_to_strip.items()))),
        )
        object.__setattr__(
            self,
            "tree_strip_ids_by_component",
            MappingProxyType(
                {
                    root_id: tuple(strip_ids)
                    for root_id, strip_ids in sorted(
                        self.tree_strip_ids_by_component.items()
                    )
                }
            ),
        )
        object.__setattr__(
            self, "cross_link_strip_ids", tuple(self.cross_link_strip_ids)
        )
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))
        if not self.source_display_graph_id:
            raise ValueError("feeder band plans require their source display graph")

        strip_by_id = {strip.strip_id: strip for strip in self.strips}
        if len(strip_by_id) != len(self.strips):
            raise ValueError("feeder band plan contains duplicate strip IDs")
        expected_node_to_strip: dict[str, str] = {}
        for strip in self.strips:
            for node_id in strip.node_ids:
                if node_id in expected_node_to_strip:
                    raise ValueError(
                        f"layout node {node_id!r} belongs to multiple strips"
                    )
                expected_node_to_strip[node_id] = strip.strip_id
        if dict(self.node_to_strip) != expected_node_to_strip:
            raise ValueError("node-to-strip mapping is incomplete or inconsistent")

        listed_tree_ids = [
            strip_id
            for strip_ids in self.tree_strip_ids_by_component.values()
            for strip_id in strip_ids
        ]
        listed_ids = listed_tree_ids + list(self.cross_link_strip_ids)
        if len(listed_ids) != len(set(listed_ids)) or set(listed_ids) != set(
            strip_by_id
        ):
            raise ValueError("strip indexes do not cover every strip exactly once")
        if any(strip_by_id[strip_id].role not in _TREE_ROLES for strip_id in listed_tree_ids):
            raise ValueError("tree strip index contains a non-tree strip")
        if any(
            strip_by_id[strip_id].role != "cross_link"
            for strip_id in self.cross_link_strip_ids
        ):
            raise ValueError("cross-link strip index contains a tree strip")


def _nodes_after(
    corridor: SerialCorridor,
    current_node_id: str,
) -> tuple[tuple[str, ...], str]:
    if corridor.start_anchor_id == current_node_id:
        return corridor.member_node_ids + (corridor.end_anchor_id,), corridor.end_anchor_id
    if corridor.end_anchor_id == current_node_id:
        return (
            tuple(reversed(corridor.member_node_ids)) + (corridor.start_anchor_id,),
            corridor.start_anchor_id,
        )
    raise ValueError(
        f"corridor {corridor.corridor_id!r} is not attached to {current_node_id!r}"
    )


def _ordered_path(
    start_node_id: str,
    corridor_ids: tuple[str, ...],
    corridor_by_id: Mapping[str, SerialCorridor],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(corridor_ids) != len(set(corridor_ids)):
        raise ValueError("a feeder band path repeats a corridor")
    unknown = sorted(set(corridor_ids) - set(corridor_by_id))
    if unknown:
        raise ValueError(f"feeder band path references unknown corridors: {unknown}")

    remaining = set(corridor_ids)
    current = start_node_id
    seen_nodes = {start_node_id}
    ordered_corridors: list[str] = []
    ordered_nodes: list[str] = []
    while remaining:
        candidates = sorted(
            corridor_id
            for corridor_id in remaining
            if current
            in {
                corridor_by_id[corridor_id].start_anchor_id,
                corridor_by_id[corridor_id].end_anchor_id,
            }
        )
        if len(candidates) != 1:
            raise ValueError(
                f"corridors do not form one unambiguous path from {start_node_id!r}"
            )
        corridor_id = candidates[0]
        additions, current = _nodes_after(corridor_by_id[corridor_id], current)
        repeated = sorted(set(additions) & seen_nodes)
        if repeated:
            raise ValueError(f"feeder band path repeats layout nodes: {repeated}")
        ordered_corridors.append(corridor_id)
        ordered_nodes.extend(additions)
        seen_nodes.update(additions)
        remaining.remove(corridor_id)
    return tuple(ordered_nodes), tuple(ordered_corridors)


def _canonical_cross_link_members(
    link: FeederCrossLink,
    corridor: SerialCorridor,
) -> tuple[str, ...]:
    members = corridor.member_node_ids
    if link.source_anchor_id < link.target_anchor_id:
        return members
    reversed_members = tuple(reversed(members))
    if link.source_anchor_id > link.target_anchor_id:
        return reversed_members
    return min(members, reversed_members)


def build_feeder_band_plan(
    graph: FeederLayoutGraph,
    skeleton: FeederSkeletonGraph,
    *,
    node_envelopes: Mapping[str, object] | None = None,
) -> FeederBandPlan:
    """Build deterministic root, branch, and cross-link strips.

    Envelope values are deliberately opaque here.  Their keys only record which
    layout nodes have measured shapes available for a later placement stage.
    """

    if graph.source_display_graph_id != skeleton.source_display_graph_id:
        raise ValueError("feeder layout graph and skeleton do not share a source")
    graph_node_ids = {
        *(node.node_id for node in graph.atomic_nodes),
        *(macro.node_id for macro in graph.room_macros),
    }
    source_node_ids = tuple(skeleton.source_layout_node_ids)
    if len(source_node_ids) != len(set(source_node_ids)):
        raise ValueError("skeleton source layout node IDs must be unique")
    if set(source_node_ids) != graph_node_ids:
        missing = sorted(graph_node_ids - set(source_node_ids))
        unexpected = sorted(set(source_node_ids) - graph_node_ids)
        raise ValueError(
            "feeder skeleton does not exactly cover layout graph nodes; "
            f"missing={missing}, unexpected={unexpected}"
        )

    envelope_keys = set((node_envelopes or {}).keys())
    unknown_envelopes = sorted(envelope_keys - set(source_node_ids))
    if unknown_envelopes:
        raise ValueError(
            f"node envelope mapping references unknown layout nodes: {unknown_envelopes}"
        )

    corridor_by_id = {
        corridor.corridor_id: corridor for corridor in skeleton.corridors
    }
    if len(corridor_by_id) != len(skeleton.corridors):
        raise ValueError("feeder skeleton contains duplicate corridor IDs")
    branch_by_id = {branch.branch_id: branch for branch in skeleton.branches}
    if len(branch_by_id) != len(skeleton.branches):
        raise ValueError("feeder skeleton contains duplicate branch IDs")

    root_paths: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for root_id in sorted(skeleton.component_roots):
        path_nodes, path_corridors = _ordered_path(
            root_id,
            tuple(skeleton.backbone_corridor_ids_by_root[root_id]),
            corridor_by_id,
        )
        root_paths[root_id] = ((root_id,) + path_nodes, path_corridors)

    branch_paths: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for branch in sorted(skeleton.branches, key=lambda item: item.branch_id):
        path_nodes, path_corridors = _ordered_path(
            branch.parent_anchor_id,
            branch.principal_corridor_ids,
            corridor_by_id,
        )
        if not path_nodes:
            raise ValueError(f"branch {branch.branch_id!r} owns no layout nodes")
        branch_paths[branch.branch_id] = (path_nodes, path_corridors)

    branch_descendant_ids: dict[str, tuple[str, ...]] = {}
    visiting: set[str] = set()

    def collect_branch_descendants(branch_id: str) -> tuple[str, ...]:
        cached = branch_descendant_ids.get(branch_id)
        if cached is not None:
            return cached
        if branch_id in visiting:
            raise ValueError("branch hierarchy contains a cycle")
        visiting.add(branch_id)
        branch = branch_by_id[branch_id]
        descendants = list(branch_paths[branch_id][0])
        for child_id in sorted(branch.child_branch_ids):
            child = branch_by_id[child_id]
            if child.component_root_id != branch.component_root_id:
                raise ValueError("a child branch belongs to a different component")
            descendants.extend(collect_branch_descendants(child_id))
        visiting.remove(branch_id)
        result = tuple(sorted(set(descendants)))
        branch_descendant_ids[branch_id] = result
        return result

    for branch_id in sorted(branch_by_id):
        collect_branch_descendants(branch_id)

    strips_by_id: dict[str, FeederBandStrip] = {}
    tree_ids_by_component: dict[str, tuple[str, ...]] = {}
    for root_id in sorted(skeleton.component_roots):
        root_strip_id = f"band:root:{root_id}"
        component_branches = sorted(
            (
                branch
                for branch in skeleton.branches
                if branch.component_root_id == root_id
            ),
            key=lambda item: item.branch_id,
        )
        tree_node_ids = list(root_paths[root_id][0])
        for branch in component_branches:
            tree_node_ids.extend(branch_paths[branch.branch_id][0])
        root_strip = FeederBandStrip(
            strip_id=root_strip_id,
            component_root_id=root_id,
            role="root",
            parent_node_id=None,
            node_ids=root_paths[root_id][0],
            corridor_ids=root_paths[root_id][1],
            depth=0,
            min_descendant_id=min(tree_node_ids),
        )
        strips_by_id[root_strip_id] = root_strip

        branch_strips: list[FeederBandStrip] = []
        for branch in component_branches:
            strip_id = f"band:branch:{branch.branch_id}"
            strip = FeederBandStrip(
                strip_id=strip_id,
                component_root_id=root_id,
                role="branch",
                parent_node_id=branch.parent_anchor_id,
                node_ids=branch_paths[branch.branch_id][0],
                corridor_ids=branch_paths[branch.branch_id][1],
                depth=branch.depth,
                min_descendant_id=min(branch_descendant_ids[branch.branch_id]),
            )
            strips_by_id[strip_id] = strip
            branch_strips.append(strip)
        branch_strips.sort(
            key=lambda strip: (strip.depth, strip.min_descendant_id, strip.strip_id)
        )
        tree_ids_by_component[root_id] = (root_strip_id,) + tuple(
            strip.strip_id for strip in branch_strips
        )

    cross_link_strips: list[FeederBandStrip] = []
    for link in sorted(skeleton.cross_links, key=lambda item: item.cross_link_id):
        members = _canonical_cross_link_members(link, corridor_by_id[link.corridor_id])
        if not members:
            continue
        strip = FeederBandStrip(
            strip_id=f"band:cross_link:{link.cross_link_id}",
            component_root_id=link.component_root_id,
            role="cross_link",
            parent_node_id=None,
            node_ids=members,
            corridor_ids=(link.corridor_id,),
            depth=0,
            min_descendant_id=min(members),
        )
        strips_by_id[strip.strip_id] = strip
        cross_link_strips.append(strip)
    cross_link_strips.sort(
        key=lambda strip: (
            strip.component_root_id,
            strip.min_descendant_id,
            strip.strip_id,
        )
    )

    ordered_strips = tuple(
        strips_by_id[strip_id]
        for root_id in sorted(tree_ids_by_component)
        for strip_id in tree_ids_by_component[root_id]
    ) + tuple(cross_link_strips)
    ownership: dict[str, list[str]] = {}
    for strip in ordered_strips:
        for node_id in strip.node_ids:
            ownership.setdefault(node_id, []).append(strip.strip_id)
    missing = sorted(set(source_node_ids) - set(ownership))
    duplicate = sorted(
        node_id for node_id, strip_ids in ownership.items() if len(strip_ids) != 1
    )
    unexpected = sorted(set(ownership) - set(source_node_ids))
    if missing or duplicate or unexpected:
        raise ValueError(
            "feeder band plan must cover each skeleton source layout node exactly "
            f"once; missing={missing}, duplicate={duplicate}, unexpected={unexpected}"
        )
    node_to_strip = {
        node_id: strip_ids[0] for node_id, strip_ids in ownership.items()
    }

    return FeederBandPlan(
        source_display_graph_id=graph.source_display_graph_id,
        strips=ordered_strips,
        node_to_strip=node_to_strip,
        tree_strip_ids_by_component=tree_ids_by_component,
        cross_link_strip_ids=tuple(strip.strip_id for strip in cross_link_strips),
        metadata={
            "planning_basis": "skeleton_corridors",
            "component_count": len(skeleton.component_roots),
            "tree_strip_count": sum(
                len(strip_ids) for strip_ids in tree_ids_by_component.values()
            ),
            "cross_link_strip_count": len(cross_link_strips),
            "owned_node_count": len(node_to_strip),
            "node_envelope_count": len(envelope_keys),
        },
    )


__all__ = [
    "FeederBandPlan",
    "FeederBandStrip",
    "build_feeder_band_plan",
]
