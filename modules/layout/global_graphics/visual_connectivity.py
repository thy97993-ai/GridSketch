from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace

from .model import GlobalGraphicsInput, MacroNodeKind, SourceTopologyNode

VISUAL_ENDPOINT_TOLERANCE = 1e-6


class _UnionFind:
    def __init__(self, keys: tuple[str, ...]) -> None:
        self._parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != key:
            parent = self._parent[key]
            self._parent[key] = root
            key = parent
        return root

    def union(self, first: str, second: str) -> None:
        left = self.find(first)
        right = self.find(second)
        if left == right:
            return
        low, high = sorted((left, right))
        self._parent[high] = low


def _eligible_visual_endpoint(
    node: SourceTopologyNode,
    incident_keys: set[str],
) -> bool:
    return (
        node.key in incident_keys
        and node.kind is MacroNodeKind.EXTERNAL_ENDPOINT
        and node.station_id is None
        and node.bounds is None
        and not node.member_paths
    )


def canonicalize_visual_endpoint_contacts(
    source: GlobalGraphicsInput,
    tolerance: float = VISUAL_ENDPOINT_TOLERANCE,
) -> GlobalGraphicsInput:
    """Merge strict graphical endpoint contacts for the macro layout only.

    The reference-aware electrical topology remains unchanged.  This derived
    view only identifies otherwise-unowned external endpoints that occupy the
    same rendered point; it never joins a line endpoint to a segment interior.
    """

    if tolerance <= 0.0:
        raise ValueError("visual endpoint tolerance must be positive")
    incident_keys = {
        node_key
        for chain in source.chains
        for node_key in chain.endpoint_node_keys
    }
    eligible = tuple(
        sorted(
            (
                node
                for node in source.topology_nodes
                if _eligible_visual_endpoint(node, incident_keys)
            ),
            key=lambda item: item.key,
        )
    )
    if len(eligible) < 2:
        return source

    union_find = _UnionFind(tuple(item.key for item in eligible))
    buckets: dict[tuple[int, int], list[SourceTopologyNode]] = defaultdict(list)
    tolerance_squared = tolerance * tolerance
    for node in eligible:
        cell = (
            math.floor(node.point[0] / tolerance),
            math.floor(node.point[1] / tolerance),
        )
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in buckets.get((cell[0] + dx, cell[1] + dy), ()):
                    distance_squared = (
                        (node.point[0] - other.point[0]) ** 2
                        + (node.point[1] - other.point[1]) ** 2
                    )
                    if distance_squared <= tolerance_squared:
                        union_find.union(node.key, other.key)
        buckets[cell].append(node)

    groups: dict[str, list[SourceTopologyNode]] = defaultdict(list)
    for node in eligible:
        groups[union_find.find(node.key)].append(node)
    merged_groups = tuple(
        tuple(sorted(items, key=lambda item: item.key))
        for items in groups.values()
        if len(items) > 1
    )
    if not merged_groups:
        return source

    canonical_by_key: dict[str, str] = {}
    merged_node_by_key: dict[str, SourceTopologyNode] = {}
    for items in sorted(merged_groups, key=lambda values: values[0].key):
        canonical = items[0]
        for node in items:
            canonical_by_key[node.key] = canonical.key
        merged_node_by_key[canonical.key] = replace(
            canonical,
            object_ids=frozenset(
                value for node in items for value in node.object_ids
            ),
            glink_refs=frozenset(
                value for node in items for value in node.glink_refs
            ),
        )

    topology_nodes: list[SourceTopologyNode] = []
    for node in source.topology_nodes:
        canonical_key = canonical_by_key.get(node.key)
        if canonical_key is None:
            topology_nodes.append(node)
        elif node.key == canonical_key:
            topology_nodes.append(merged_node_by_key[canonical_key])

    chains = tuple(
        replace(
            chain,
            endpoint_node_keys=tuple(
                canonical_by_key.get(node_key, node_key)
                for node_key in chain.endpoint_node_keys
            ),
        )
        for chain in source.chains
    )
    return replace(source, topology_nodes=tuple(topology_nodes), chains=chains)
