from __future__ import annotations

from collections import defaultdict, deque

from .model import (
    LayoutComponent,
    LayoutFeeder,
    LayoutForest,
    LayoutGraph,
    MacroIssueCode,
    MacroLayoutFailure,
    MacroPruningResult,
    MacroSnapshot,
    StructuralEdge,
)

_FATAL_SNAPSHOT_CODES = {
    MacroIssueCode.MACRO_SNAPSHOT_FAILED,
    MacroIssueCode.BOUNDARY_PORT_AMBIGUOUS,
    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
}


def _adjacency(edges: tuple[StructuralEdge, ...]) -> dict[str, tuple[tuple[str, str], ...]]:
    values: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in edges:
        values[edge.start_node].append((edge.end_node, edge.key))
        values[edge.end_node].append((edge.start_node, edge.key))
    return {
        key: tuple(sorted(items, key=lambda item: (item[0], item[1])))
        for key, items in values.items()
    }


def build_layout_graph(snapshot: MacroSnapshot) -> LayoutGraph:
    fatal = tuple(issue for issue in snapshot.issues if issue.code in _FATAL_SNAPSHOT_CODES)
    if fatal:
        raise MacroLayoutFailure(min(fatal, key=lambda item: (item.code.value, item.key)))
    node_keys = {item.key for item in snapshot.stations} | {
        item.key for item in snapshot.atomic_nodes
    }
    for edge in snapshot.edges:
        if edge.start_node not in node_keys or edge.end_node not in node_keys:
            from .model import MacroIssue

            raise MacroLayoutFailure(
                MacroIssue(
                    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                    edge.key,
                    "structural edge endpoint is missing",
                    paths=edge.member_paths,
                )
            )

    adjacency = _adjacency(snapshot.edges)
    remaining = set(node_keys)
    components: list[tuple[str, ...]] = []
    while remaining:
        start = min(remaining)
        queue = deque([start])
        visited: set[str] = set()
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(
                neighbour
                for neighbour, _edge_key in adjacency.get(node, ())
                if neighbour not in visited
            )
        remaining.difference_update(visited)
        components.append(tuple(sorted(visited)))
    return LayoutGraph(
        station_nodes=tuple(sorted(snapshot.stations, key=lambda item: item.key)),
        atomic_nodes=tuple(sorted(snapshot.atomic_nodes, key=lambda item: item.key)),
        edges=tuple(sorted(snapshot.edges, key=lambda item: item.key)),
        components=tuple(sorted(components, key=lambda item: item[0] if item else "")),
    )


def prune_layout_graph(graph: LayoutGraph) -> tuple[LayoutGraph, MacroPruningResult]:
    """Exclude graphical islands that cannot participate in station layout."""

    station_keys = {item.key for item in graph.station_nodes}
    retained_components: list[tuple[str, ...]] = []
    removed_components: list[tuple[str, ...]] = []
    for component in graph.components:
        component_stations = station_keys.intersection(component)
        is_zero_edge_single_station = len(component) == 1 and bool(component_stations)
        if not component_stations or is_zero_edge_single_station:
            removed_components.append(component)
        else:
            retained_components.append(component)

    removed_node_keys = {
        key for component in removed_components for key in component
    }
    removed_stations = tuple(
        item for item in graph.station_nodes if item.key in removed_node_keys
    )
    removed_atomics = tuple(
        item for item in graph.atomic_nodes if item.key in removed_node_keys
    )
    removed_edges = tuple(
        item
        for item in graph.edges
        if item.start_node in removed_node_keys or item.end_node in removed_node_keys
    )
    retained_node_keys = {
        key for component in retained_components for key in component
    }
    retained = LayoutGraph(
        station_nodes=tuple(
            item for item in graph.station_nodes if item.key in retained_node_keys
        ),
        atomic_nodes=tuple(
            item for item in graph.atomic_nodes if item.key in retained_node_keys
        ),
        edges=tuple(
            item
            for item in graph.edges
            if item.start_node in retained_node_keys and item.end_node in retained_node_keys
        ),
        components=tuple(retained_components),
    )
    report = MacroPruningResult(
        original_component_count=len(graph.components),
        retained_component_count=len(retained_components),
        removed_station_keys=tuple(item.key for item in removed_stations),
        removed_atomic_node_keys=tuple(item.key for item in removed_atomics),
        removed_edge_keys=tuple(item.key for item in removed_edges),
        removed_node_member_paths=tuple(
            sorted(
                {
                    path
                    for item in removed_stations + removed_atomics
                    for path in item.member_paths
                }
            )
        ),
        removed_edge_member_paths=tuple(
            sorted({path for item in removed_edges for path in item.member_paths})
        ),
    )
    return retained, report


class _UnionFind:
    def __init__(self, keys: tuple[str, ...]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != key:
            parent = self.parent[key]
            self.parent[key] = root
            key = parent
        return root

    def union(self, first: str, second: str) -> bool:
        left = self.find(first)
        right = self.find(second)
        if left == right:
            return False
        low, high = sorted((left, right))
        self.parent[high] = low
        return True


def _component_hub(
    node_keys: tuple[str, ...],
    edges: tuple[StructuralEdge, ...],
    station_keys: set[str],
) -> str:
    candidates = tuple(key for key in node_keys if key in station_keys) or node_keys
    if not candidates:
        from .model import MacroIssue

        raise MacroLayoutFailure(
            MacroIssue(
                MacroIssueCode.LAYOUT_HUB_NOT_FOUND,
                "component",
                "layout component has no node",
            )
        )
    weighted_degree: dict[str, int] = defaultdict(int)
    ordinary_degree: dict[str, int] = defaultdict(int)
    for edge in edges:
        weighted_degree[edge.start_node] += edge.evidence_weight
        weighted_degree[edge.end_node] += edge.evidence_weight
        ordinary_degree[edge.start_node] += 1
        ordinary_degree[edge.end_node] += 1
    return min(
        candidates,
        key=lambda key: (-weighted_degree[key], -ordinary_degree[key], key),
    )


def _feeders(
    component_key: str,
    hub_key: str,
    tree_edges: tuple[StructuralEdge, ...],
) -> tuple[LayoutFeeder, ...]:
    adjacency = _adjacency(tree_edges)
    roots = sorted(adjacency.get(hub_key, ()), key=lambda item: (item[0], item[1]))
    result: list[LayoutFeeder] = []
    owned: set[str] = set()
    for index, (root, root_edge) in enumerate(roots, 1):
        queue = deque([(root, hub_key)])
        nodes: list[str] = []
        edges: list[str] = [root_edge]
        while queue:
            node, parent = queue.popleft()
            if node in owned:
                continue
            owned.add(node)
            nodes.append(node)
            for neighbour, edge_key in adjacency.get(node, ()):
                if neighbour == parent or neighbour == hub_key:
                    continue
                edges.append(edge_key)
                queue.append((neighbour, node))
        result.append(
            LayoutFeeder(
                key=f"LF{index:03d}",
                component_key=component_key,
                hub_key=hub_key,
                root_node=root,
                node_keys=tuple(nodes),
                tree_edge_keys=tuple(dict.fromkeys(edges)),
            )
        )
    return tuple(result)


def build_layout_forest(
    graph: LayoutGraph,
    *,
    preferred_hub_key: str | None = None,
) -> LayoutForest:
    """Choose drawing roots; an optional existing anchor does not alter edges."""
    if preferred_hub_key is not None and not any(
        preferred_hub_key in nodes for nodes in graph.components
    ):
        from .model import MacroIssue

        raise MacroLayoutFailure(MacroIssue(
            MacroIssueCode.LAYOUT_HUB_NOT_FOUND,
            preferred_hub_key,
            "preferred layout hub is not a retained graph node",
        ))
    edge_by_key = {edge.key: edge for edge in graph.edges}
    station_keys = {item.key for item in graph.station_nodes}
    components: list[LayoutComponent] = []
    for component_index, node_keys in enumerate(graph.components, 1):
        component_set = set(node_keys)
        component_edges = tuple(
            edge
            for edge in graph.edges
            if edge.start_node in component_set and edge.end_node in component_set
        )
        hub_key = (
            preferred_hub_key
            if preferred_hub_key in component_set
            else _component_hub(node_keys, component_edges, station_keys)
        )
        union_find = _UnionFind(node_keys)
        tree_keys: list[str] = []
        chord_keys: list[str] = []
        for edge in sorted(component_edges, key=lambda item: (-item.evidence_weight, item.key)):
            if union_find.union(edge.start_node, edge.end_node):
                tree_keys.append(edge.key)
            else:
                chord_keys.append(edge.key)
        component_key = f"component:{component_index:03d}"
        tree_edges = tuple(edge_by_key[key] for key in tree_keys)
        feeders = _feeders(component_key, hub_key, tree_edges)
        owned = [node for feeder in feeders for node in feeder.node_keys]
        valid = (
            len(tree_keys) == max(0, len(node_keys) - 1)
            and len(owned) == len(set(owned))
            and set(owned) == set(node_keys) - {hub_key}
        )
        if not valid:
            from .model import MacroIssue

            raise MacroLayoutFailure(
                MacroIssue(
                    MacroIssueCode.LAYOUT_FOREST_INVALID,
                    component_key,
                    "maximum-weight layout forest failed ownership invariants",
                )
            )
        components.append(
            LayoutComponent(
                key=component_key,
                node_keys=node_keys,
                hub_key=hub_key,
                tree_edge_keys=tuple(sorted(tree_keys)),
                chord_edge_keys=tuple(sorted(chord_keys)),
                feeders=feeders,
            )
        )
    return LayoutForest(tuple(components))
