"""Deterministic source tracing over the physical incidence graph."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from dataclasses import replace

from .models import (
    BackupSupplyPath,
    Diagnostic,
    DiagnosticSeverity,
    EquipmentOperatingState,
    EquipmentState,
    IncidenceTopology,
    NodeKey,
    NodeKind,
    NodeScope,
    OperatingSnapshot,
    SourceAnchor,
    SourceBus,
    TraceMode,
    TracePath,
    TraceResult,
)


DEFAULT_TRACE_PATHS = 10
MAX_TRACE_PATHS = 50
SWITCH_TYPE_CODES = frozenset(
    {"1321", "1322", "1705", "1706", "1707", "1708", "1709"}
)


def _edge_adjacency(
    topology: IncidenceTopology,
) -> Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]]:
    adjacent: dict[NodeKey, list[tuple[NodeKey, str]]] = defaultdict(list)
    for edge in topology.edges:
        adjacent[edge.source].append((edge.target, edge.edge_id))
        adjacent[edge.target].append((edge.source, edge.edge_id))
    return {
        key: tuple(
            sorted(values, key=lambda item: (item[0].stable_id, item[1]))
        )
        for key, values in adjacent.items()
    }


def find_source_anchors(topology: IncidenceTopology) -> tuple[SourceAnchor, ...]:
    """Return exact main/distribution terminal shared-connectivity anchors.

    An anchor exists only when terminals from both scopes directly reference
    the same connectivity raw ID.  ``START_ST_ID`` and names are intentionally
    absent from this rule and never become electrical edges.
    """

    adjacency = _edge_adjacency(topology)
    connectivity_by_raw_id: dict[str, list[NodeKey]] = defaultdict(list)
    for node in topology.nodes_of_kind(NodeKind.CONNECTIVITY_NODE):
        connectivity_by_raw_id[node.key.raw_id].append(node.key)

    anchors: list[SourceAnchor] = []
    for raw_id in sorted(connectivity_by_raw_id):
        connectivity_keys = tuple(
            sorted(
                connectivity_by_raw_id[raw_id],
                key=lambda item: item.stable_id,
            )
        )
        terminal_keys = {
            neighbor
            for connectivity_key in connectivity_keys
            for neighbor, _ in adjacency.get(connectivity_key, ())
            if neighbor.kind is NodeKind.TERMINAL
        }
        distribution_terminals = tuple(
            sorted(
                (
                    key
                    for key in terminal_keys
                    if key.scope is NodeScope.DISTRIBUTION
                ),
                key=lambda item: item.stable_id,
            )
        )
        transmission_terminals = tuple(
            sorted(
                (
                    key
                    for key in terminal_keys
                    if key.scope is NodeScope.TRANSMISSION
                ),
                key=lambda item: item.stable_id,
            )
        )
        if not distribution_terminals or not transmission_terminals:
            continue

        # The public catalog currently exposes a single SHARED key.  The
        # fallback keeps exact-ID behavior deterministic if a future context
        # preserves distinct scope-specific keys, without inventing an edge.
        anchor_key = min(
            connectivity_keys,
            key=lambda item: (
                0
                if item.scope is NodeScope.SHARED
                else 1
                if item.scope is NodeScope.DISTRIBUTION
                else 2,
                item.stable_id,
            ),
        )
        anchors.append(
            SourceAnchor(
                connectivity_node_key=anchor_key,
                distribution_terminal_keys=distribution_terminals,
                transmission_terminal_keys=transmission_terminals,
            )
        )

    return tuple(
        sorted(
            anchors,
            key=lambda item: item.connectivity_node_key.stable_id,
        )
    )


def _is_switch(
    key: NodeKey,
    *,
    nodes_by_key: Mapping[NodeKey, object],
    states_by_key: Mapping[NodeKey, EquipmentOperatingState],
) -> bool:
    if key.kind is not NodeKind.EQUIPMENT:
        return False
    if key in states_by_key:
        return True
    return nodes_by_key[key].equipment_type_code in SWITCH_TYPE_CODES


def _can_expand(
    key: NodeKey,
    *,
    mode: TraceMode,
    nodes_by_key: Mapping[NodeKey, object],
    states_by_key: Mapping[NodeKey, EquipmentOperatingState],
) -> bool:
    """Decide whether traversal may pass through the current graph node."""

    if not _is_switch(
        key,
        nodes_by_key=nodes_by_key,
        states_by_key=states_by_key,
    ):
        return True
    operating_state = states_by_key.get(key)
    if operating_state is None:
        # A switch omitted from a caller-supplied snapshot is treated exactly
        # like the Q&A no-telemetry case: closed for traversal, but auditable as
        # an assumption in the returned path.
        return True
    if operating_state.state is EquipmentState.OPEN:
        return False
    if operating_state.state is EquipmentState.CLOSED:
        return True
    return mode is TraceMode.POSSIBLE


def _node_in_target_feeder(
    key: NodeKey,
    *,
    target_feeder_id: str | None,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
    nodes_by_key: Mapping[NodeKey, object],
) -> bool:
    """Keep current-side traversal inside the target distribution feeder.

    Distribution terminals do not carry feeder IDs themselves.  Their
    adjacent equipment provides the ownership evidence; a terminal remains
    eligible when it touches the target feeder, while equipment belonging only
    to another feeder is rejected.  Transmission and shared boundary nodes
    are intentionally allowed so the source-anchor boundary can be reached.
    """

    if not target_feeder_id:
        return True
    node = nodes_by_key[key]
    if node.key.scope is not NodeScope.DISTRIBUTION:
        return True
    if node.feeder_id:
        return node.feeder_id == target_feeder_id
    if node.key.kind is not NodeKind.TERMINAL:
        return True
    adjacent_feeders = {
        neighbor_node.feeder_id
        for neighbor, _ in adjacency.get(key, ())
        if (
            (neighbor_node := nodes_by_key[neighbor]).key.scope is NodeScope.DISTRIBUTION
            and neighbor_node.feeder_id
        )
    }
    return not adjacent_feeders or target_feeder_id in adjacent_feeders


def _iter_shortest_paths(
    target_key: NodeKey,
    source_key: NodeKey,
    predecessors: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
) -> Iterator[tuple[tuple[NodeKey, ...], tuple[str, ...]]]:
    """Iteratively enumerate a predecessor DAG in a stable order."""

    stack: list[tuple[NodeKey, tuple[NodeKey, ...], tuple[str, ...]]] = [
        (source_key, (source_key,), ())
    ]
    while stack:
        current, reversed_nodes, reversed_edges = stack.pop()
        if current == target_key:
            yield tuple(reversed(reversed_nodes)), tuple(reversed(reversed_edges))
            continue
        ordered = sorted(
            predecessors.get(current, ()),
            key=lambda item: (item[0].stable_id, item[1]),
            reverse=True,
        )
        for previous, edge_id in ordered:
            stack.append(
                (
                    previous,
                    (*reversed_nodes, previous),
                    (*reversed_edges, edge_id),
                )
            )


def _path_state_evidence(
    node_keys: tuple[NodeKey, ...],
    *,
    nodes_by_key: Mapping[NodeKey, object],
    states_by_key: Mapping[NodeKey, EquipmentOperatingState],
) -> tuple[tuple[NodeKey, ...], tuple[NodeKey, ...]]:
    assumed: list[NodeKey] = []
    unknown: list[NodeKey] = []
    for key in node_keys:
        if not _is_switch(
            key,
            nodes_by_key=nodes_by_key,
            states_by_key=states_by_key,
        ):
            continue
        operating_state = states_by_key.get(key)
        if operating_state is None or operating_state.assumed:
            assumed.append(key)
        elif operating_state.state is EquipmentState.UNKNOWN:
            unknown.append(key)
    return tuple(assumed), tuple(unknown)


def _trace_single(
    topology: IncidenceTopology,
    snapshot: OperatingSnapshot,
    target_key: NodeKey,
    *,
    mode: TraceMode | str = TraceMode.DEFINITE,
    max_paths: int = DEFAULT_TRACE_PATHS,
    anchors: tuple[SourceAnchor, ...] | None = None,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]] | None = None,
    target_feeder_id: str | None = None,
) -> tuple[TraceResult, tuple[NodeKey, ...], frozenset[NodeKey]]:
    """Trace stable shortest incidence-hop paths from equipment to sources.

    ``definite`` traversal blocks both open and unknown switches. ``possible``
    still blocks open switches but may cross unknown ones.  No-telemetry
    defaults are traversable in both modes and are explicitly marked on every
    affected path.  Up to max_paths paths are materialized; the exact remainder
    is reported by ``suppressed_path_count``.
    """

    selected_mode = TraceMode(mode)
    if not 1 <= max_paths <= MAX_TRACE_PATHS:
        raise ValueError(f"max_paths must be between 1 and {MAX_TRACE_PATHS}")
    if topology.dataset_fingerprint != snapshot.dataset_fingerprint:
        raise ValueError("topology and operating snapshot fingerprints differ")

    nodes_by_key = topology.nodes_by_key
    if target_key not in nodes_by_key:
        raise KeyError(f"target is absent from topology: {target_key.stable_id}")
    if target_key.kind is not NodeKind.EQUIPMENT:
        raise ValueError("source tracing target must be an equipment node")

    if anchors is None:
        anchors = find_source_anchors(topology)
    anchor_by_key = {
        anchor.connectivity_node_key: anchor
        for anchor in anchors
    }
    diagnostics: list[Diagnostic] = []
    if not anchors:
        diagnostics.append(
            Diagnostic(
                code="TRACE_SOURCE_ANCHOR_NOT_FOUND",
                severity=DiagnosticSeverity.WARNING,
                subject=target_key.stable_id,
                message=(
                    "no connectivity node is referenced by both transmission "
                    "and distribution terminals"
                ),
            )
        )
        return (
            TraceResult(
            target_key=target_key,
            mode=selected_mode,
            source_anchors=(),
            paths=(),
            suppressed_path_count=0,
            diagnostics=tuple(diagnostics),
            ),
            (),
            frozenset((target_key,)),
        )

    if adjacency is None:
        adjacency = _edge_adjacency(topology)
    states_by_key = snapshot.states_by_key
    distances: dict[NodeKey, int] = {target_key: 0}
    predecessor_lists: dict[NodeKey, list[tuple[NodeKey, str]]] = defaultdict(list)
    queue: deque[NodeKey] = deque((target_key,))
    blocked_open_switches: set[NodeKey] = set()

    while queue:
        current = queue.popleft()
        if current in anchor_by_key and current != target_key:
            # A source anchor is an endpoint.  Do not continue into the main
            # grid and then report another source behind the first one.
            continue
        if current != target_key and not _can_expand(
            current,
            mode=selected_mode,
            nodes_by_key=nodes_by_key,
            states_by_key=states_by_key,
        ):
            if _is_switch(
                current,
                nodes_by_key=nodes_by_key,
                states_by_key=states_by_key,
            ):
                operating_state = states_by_key.get(current)
                if (
                    operating_state is not None
                    and operating_state.state is EquipmentState.OPEN
                ):
                    blocked_open_switches.add(current)
            continue
        next_distance = distances[current] + 1
        for neighbor, edge_id in adjacency.get(current, ()):
            if not _node_in_target_feeder(
                neighbor,
                target_feeder_id=target_feeder_id,
                adjacency=adjacency,
                nodes_by_key=nodes_by_key,
            ):
                continue
            known_distance = distances.get(neighbor)
            if known_distance is None:
                distances[neighbor] = next_distance
                predecessor_lists[neighbor].append((current, edge_id))
                queue.append(neighbor)
            elif known_distance == next_distance:
                predecessor_lists[neighbor].append((current, edge_id))

    predecessors = {
        key: tuple(
            sorted(values, key=lambda item: (item[0].stable_id, item[1]))
        )
        for key, values in predecessor_lists.items()
    }
    path_counts: dict[NodeKey, int] = {target_key: 1}
    for key in sorted(
        distances,
        key=lambda item: (distances[item], item.stable_id),
    ):
        if key == target_key:
            continue
        path_counts[key] = sum(
            path_counts.get(previous, 0)
            for previous, _ in predecessors.get(key, ())
        )

    reachable_anchors = tuple(
        sorted(
            (
                anchor
                for anchor in anchors
                if anchor.connectivity_node_key in distances
            ),
            key=lambda item: (
                distances[item.connectivity_node_key],
                item.connectivity_node_key.stable_id,
            ),
        )
    )
    total_shortest_path_count = sum(
        path_counts[anchor.connectivity_node_key]
        for anchor in reachable_anchors
    )

    paths: list[TracePath] = []
    materialized_by_anchor: dict[NodeKey, int] = defaultdict(int)
    for anchor in reachable_anchors:
        for node_keys, edge_ids in _iter_shortest_paths(
            target_key,
            anchor.connectivity_node_key,
            predecessors,
        ):
            if len(paths) >= max_paths:
                break
            assumed, unknown = _path_state_evidence(
                node_keys,
                nodes_by_key=nodes_by_key,
                states_by_key=states_by_key,
            )
            paths.append(
                TracePath(
                    source_anchor=anchor,
                    node_keys=node_keys,
                    edge_ids=edge_ids,
                    assumed_closed_switch_keys=assumed,
                    unknown_switch_keys=unknown,
                )
            )
            materialized_by_anchor[anchor.connectivity_node_key] += 1
        if len(paths) >= max_paths:
            break

    suppressed_path_counts_by_anchor = {
        anchor.connectivity_node_key.stable_id: (
            path_counts[anchor.connectivity_node_key]
            - materialized_by_anchor[anchor.connectivity_node_key]
        )
        for anchor in reachable_anchors
        if (
            path_counts[anchor.connectivity_node_key]
            - materialized_by_anchor[anchor.connectivity_node_key]
        )
        > 0
    }
    suppressed_path_count = sum(suppressed_path_counts_by_anchor.values())
    if not paths:
        diagnostics.append(
            Diagnostic(
                code="TRACE_SOURCE_UNREACHABLE",
                severity=DiagnosticSeverity.WARNING,
                subject=target_key.stable_id,
                message=(
                    f"no {selected_mode.value} source path remains under the "
                    "current switch-state rules"
                ),
            )
        )
    if suppressed_path_count:
        diagnostics.append(
            Diagnostic(
                code="TRACE_PATHS_SUPPRESSED",
                severity=DiagnosticSeverity.INFO,
                subject=target_key.stable_id,
                message=(
                    f"{suppressed_path_count} additional stable shortest "
                    "incidence-hop paths were not materialized"
                ),
            )
        )

    result = TraceResult(
        target_key=target_key,
        mode=selected_mode,
        # Store every reachable anchor independently from the globally capped
        # materialized path list.  This keeps multi-source evidence complete.
        source_anchors=reachable_anchors,
        paths=tuple(paths),
        suppressed_path_count=suppressed_path_count,
        diagnostics=tuple(diagnostics),
        suppressed_path_counts_by_anchor=suppressed_path_counts_by_anchor,
    )
    return result, tuple(sorted(blocked_open_switches)), frozenset(distances)


def _source_side_search(
    anchor: NodeKey,
    *,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
    nodes_by_key: Mapping[NodeKey, object],
    states_by_key: Mapping[NodeKey, EquipmentOperatingState],
    mode: TraceMode,
    source_bus_keys: set[NodeKey] | frozenset[NodeKey],
    anchor_keys: frozenset[NodeKey],
) -> tuple[dict[NodeKey, tuple[tuple[NodeKey, str], ...]], tuple[NodeKey, ...], tuple[NodeKey, ...]]:
    """Find first buses on each conductive upstream branch, regardless of ledger station.

    Stop at the electrical connection of each first bus, completing only its
    terminal-to-equipment leg. A bus is usually a leaf off a connectivity node;
    stopping only at that leaf would let sibling bus-tie branches bypass it.
    The predecessor DAG also supplies the drawing corridor.
    """
    bus_terminals: dict[NodeKey, set[NodeKey]] = defaultdict(set)
    bus_connections: dict[NodeKey, set[NodeKey]] = defaultdict(set)
    for bus in source_bus_keys:
        for terminal, _ in adjacency.get(bus, ()):
            if terminal.kind is not NodeKind.TERMINAL:
                continue
            bus_terminals[terminal].add(bus)
            for connection, _ in adjacency.get(terminal, ()):
                if connection.kind is NodeKind.CONNECTIVITY_NODE:
                    bus_connections[connection].add(terminal)
    distances = {anchor: 0}
    predecessors: dict[NodeKey, list[tuple[NodeKey, str]]] = defaultdict(list)
    queue = deque((anchor,))
    buses: set[NodeKey] = set()
    blocked: set[NodeKey] = set()
    while queue:
        current = queue.popleft()
        if current in source_bus_keys:
            buses.add(current)
            continue
        if current != anchor and not _can_expand(
            current, mode=mode, nodes_by_key=nodes_by_key, states_by_key=states_by_key,
        ):
            blocked.add(current)
            continue
        for neighbor, edge_id in adjacency.get(current, ()):
            if current in bus_connections and neighbor not in bus_connections[current]:
                continue
            if current in bus_terminals and neighbor not in bus_terminals[current]:
                continue
            if neighbor.scope is NodeScope.DISTRIBUTION:
                continue
            if neighbor in anchor_keys and neighbor != anchor:
                continue
            distance = distances[current] + 1
            known = distances.get(neighbor)
            if known is None:
                distances[neighbor] = distance
                predecessors[neighbor].append((current, edge_id))
                queue.append(neighbor)
            elif known == distance:
                predecessors[neighbor].append((current, edge_id))
    return (
        {key: tuple(sorted(values)) for key, values in predecessors.items()},
        tuple(sorted(buses)),
        tuple(sorted(blocked)),
    )


def _unresolved_source_ends(
    anchor: NodeKey,
    predecessors: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
) -> tuple[NodeKey, ...]:
    """Retain explored upstream ends even when none reaches a bus."""
    parents = {parent for values in predecessors.values() for parent, _ in values}
    leaves = set(predecessors) - parents
    endpoints = {key for key in leaves
                 if key.kind not in {NodeKind.TERMINAL, NodeKind.LINE_END}}
    # A line-end record may contribute a dangling terminal at the interface.
    # It is evidence, not a second upstream supply branch. For a device with
    # a terminal lacking a connection, retain the device as the known end.
    for leaf in leaves:
        if leaf.kind is NodeKind.TERMINAL:
            endpoints.update(parent for parent, _ in predecessors[leaf]
                             if parent.kind is NodeKind.EQUIPMENT)
    return tuple(sorted(endpoints)) or (anchor,)


def _complete_current_trace_corridor(
    topology: IncidenceTopology,
    snapshot: OperatingSnapshot,
    trace_result: TraceResult,
) -> tuple[set[NodeKey], set[str], set[NodeKey]]:
    """Draw the same conductive search as the result, including capped paths.

    Union predecessor DAGs rather than enumerating all alternative paths.
    Ledger feeder and station values do not remove physically reached sources.
    """
    target_key = trace_result.target_key
    nodes_by_key = topology.nodes_by_key
    anchors = frozenset(a.connectivity_node_key for a in trace_result.source_anchors)
    if not anchors:
        return {target_key}, set(), set()
    all_anchors = frozenset(a.connectivity_node_key for a in find_source_anchors(topology))
    adjacency = _edge_adjacency(topology)
    states_by_key = snapshot.states_by_key
    mode = TraceMode(trace_result.mode)
    distances = {target_key: 0}
    predecessors: dict[NodeKey, list[tuple[NodeKey, str]]] = defaultdict(list)
    queue = deque((target_key,))
    while queue:
        current = queue.popleft()
        if current in all_anchors and current != target_key:
            continue
        if current != target_key and not _can_expand(
            current, mode=mode, nodes_by_key=nodes_by_key, states_by_key=states_by_key,
        ):
            continue
        for neighbor, edge_id in adjacency.get(current, ()):
            distance = distances[current] + 1
            known = distances.get(neighbor)
            if known is None:
                distances[neighbor] = distance
                predecessors[neighbor].append((current, edge_id))
                queue.append(neighbor)
            elif known == distance:
                predecessors[neighbor].append((current, edge_id))
    current_nodes: set[NodeKey] = {target_key}
    current_edges: set[str] = set()
    current_buses: set[NodeKey] = set()

    def include(end: NodeKey, parents: Mapping[NodeKey, object]) -> None:
        pending = [end]
        visited: set[NodeKey] = set()
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            current_nodes.add(key)
            for previous, edge_id in parents.get(key, ()):
                current_edges.add(edge_id)
                pending.append(previous)

    source_bus_keys = set(_find_source_buses(topology))
    for anchor in sorted(anchors):
        if anchor not in distances:
            continue
        include(anchor, predecessors)
        parents, buses, _ = _source_side_search(
            anchor, adjacency=adjacency, nodes_by_key=nodes_by_key,
            states_by_key=states_by_key, mode=mode,
            source_bus_keys=source_bus_keys, anchor_keys=all_anchors,
        )
        for bus in buses:
            include(bus, parents)
            current_buses.add(bus)
        if not buses:
            # Preserve all explored evidence, including orphan line-end
            # terminals, without materializing each terminal as a supply path.
            for key, incoming in parents.items():
                current_nodes.add(key)
                for previous, edge_id in incoming:
                    current_nodes.add(previous)
                    current_edges.add(edge_id)
    return current_nodes, current_edges, current_buses


def _trace_node_blocked_for_corridor(
    key: NodeKey,
    *,
    nodes_by_key: Mapping[NodeKey, TopologyNode],
    states_by_key: Mapping[NodeKey, EquipmentOperatingState],
    mode: TraceMode,
) -> bool:
    if not _is_switch(
        key,
        nodes_by_key=nodes_by_key,
        states_by_key=states_by_key,
    ):
        return False
    state = states_by_key.get(key)
    if state is None:
        return False
    if state.state is EquipmentState.OPEN:
        return True
    return state.state is EquipmentState.UNKNOWN and mode is TraceMode.DEFINITE


def _find_source_buses(topology: IncidenceTopology) -> tuple[NodeKey, ...]:
    """Return main-grid bus (type 1301) equipment nodes used as power sources."""

    return tuple(
        sorted(
            node.key
            for node in topology.nodes_of_kind(NodeKind.EQUIPMENT)
            if node.equipment_type_code == "1301"
        )
    )


def _shortest_topology_path(
    start_key: NodeKey,
    *,
    is_goal: object,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
    excluded: frozenset[NodeKey] = frozenset(),
    node_allowed: object | None = None,
) -> tuple[tuple[NodeKey, ...], tuple[str, ...]] | None:
    """Return shortest topology path (ignoring switch state) to a goal node."""

    parent: dict[NodeKey, tuple[NodeKey, str]] = {}
    visited: set[NodeKey] = {start_key}
    queue: deque[NodeKey] = deque((start_key,))
    while queue:
        current = queue.popleft()
        if is_goal(current):
            nodes: list[NodeKey] = [current]
            edges: list[str] = []
            while current != start_key:
                previous, edge_id = parent[current]
                edges.append(edge_id)
                nodes.append(previous)
                current = previous
            nodes.reverse()
            edges.reverse()
            return tuple(nodes), tuple(edges)
        for neighbor, edge_id in adjacency.get(current, ()):
            if neighbor in visited or neighbor in excluded:
                continue
            if node_allowed is not None and not node_allowed(neighbor):
                continue
            visited.add(neighbor)
            parent[neighbor] = (current, edge_id)
            queue.append(neighbor)
    return None


def _switch_side_nodes(
    switch_key: NodeKey,
    *,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
) -> tuple[NodeKey, ...]:
    """Return connectivity nodes on both sides of a switch."""

    sides: set[NodeKey] = set()
    for terminal_key, _ in adjacency.get(switch_key, ()):
        if terminal_key.kind is not NodeKind.TERMINAL:
            continue
        for neighbor, _ in adjacency.get(terminal_key, ()):
            if neighbor.kind is NodeKind.CONNECTIVITY_NODE:
                sides.add(neighbor)
    return tuple(sorted(sides))


def _find_own_buses(
    target_feeder_id: str | None,
    feeder_station: Mapping[str, str] | None,
    *,
    source_bus_set: set[NodeKey],
    nodes_by_key: Mapping[NodeKey, object],
) -> frozenset[NodeKey]:
    """Return buses in the target feeder's own substation."""

    if feeder_station is None or not target_feeder_id:
        return frozenset()
    station_id = feeder_station.get(target_feeder_id)
    if not station_id:
        return frozenset()
    return frozenset(
        bus_key
        for bus_key in source_bus_set
        if nodes_by_key[bus_key].station_id == station_id
    )


def _conductive_shortest_path(
    start_key: NodeKey,
    goal_set: set[NodeKey],
    *,
    adjacency: Mapping[NodeKey, tuple[tuple[NodeKey, str], ...]],
    states_by_key: Mapping[NodeKey, object],
    nodes_by_key: Mapping[NodeKey, object],
    target_feeder_id: str | None = None,
) -> tuple[tuple[NodeKey, ...], tuple[str, ...]] | None:
    """Return shortest conductive path (closed switches only) to a goal."""

    parent: dict[NodeKey, tuple[NodeKey, str]] = {}
    visited: set[NodeKey] = {start_key}
    queue: deque[NodeKey] = deque((start_key,))
    while queue:
        current = queue.popleft()
        if current in goal_set:
            nodes: list[NodeKey] = [current]
            edges: list[str] = []
            while current != start_key:
                previous, edge_id = parent[current]
                edges.append(edge_id)
                nodes.append(previous)
                current = previous
            nodes.reverse()
            edges.reverse()
            return tuple(nodes), tuple(edges)
        if current != start_key and not _can_expand(
            current,
            mode=TraceMode.DEFINITE,
            nodes_by_key=nodes_by_key,
            states_by_key=states_by_key,
        ):
            continue
        for neighbor, edge_id in adjacency.get(current, ()):
            if not _node_in_target_feeder(
                neighbor,
                target_feeder_id=target_feeder_id,
                adjacency=adjacency,
                nodes_by_key=nodes_by_key,
            ):
                continue
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = (current, edge_id)
                queue.append(neighbor)
    return None


def trace_source_paths(
    topology: IncidenceTopology,
    snapshot: OperatingSnapshot,
    target_key: NodeKey,
    *,
    mode: TraceMode | str = TraceMode.DEFINITE,
    max_paths: int = DEFAULT_TRACE_PATHS,
    feeder_station: Mapping[str, str] | None = None,
) -> TraceResult:
    """Trace current source paths plus counterfactual backup supply paths.

    The base result uses the real switch-state rules.  For every open switch
    that blocks the base traversal, one counterfactual run closes it and keeps
    only paths that pass through that switch and reach a source anchor not
    already reachable in the base state.  Those paths are reported as backup
    supply paths and never overwrite the base paths.
    """

    if not 1 <= max_paths <= MAX_TRACE_PATHS:
        raise ValueError(f"max_paths must be between 1 and {MAX_TRACE_PATHS}")
    if topology.dataset_fingerprint != snapshot.dataset_fingerprint:
        raise ValueError("topology and operating snapshot fingerprints differ")
    nodes_by_key = topology.nodes_by_key
    if target_key not in nodes_by_key:
        raise KeyError(f"target is absent from topology: {target_key.stable_id}")
    if target_key.kind is not NodeKind.EQUIPMENT:
        raise ValueError("source tracing target must be an equipment node")

    anchors = find_source_anchors(topology)
    adjacency = _edge_adjacency(topology)
    selected_mode = TraceMode(mode)
    target_feeder_id = nodes_by_key[target_key].feeder_id
    base, blocked_open_switches, base_reachable = _trace_single(
        topology,
        snapshot,
        target_key,
        mode=selected_mode,
        max_paths=max_paths,
        anchors=anchors,
        adjacency=adjacency,
        target_feeder_id=None,
    )
    # Ownership is diagnostic metadata, not an electrical edge or traversal
    # barrier.  Every returned current path still obeys the selected states.
    source_buses = _find_source_buses(topology)
    source_bus_set = set(source_buses)
    states_by_key = snapshot.states_by_key
    target_station = (
        feeder_station.get(target_feeder_id)
        if feeder_station is not None and target_feeder_id
        else None
    )
    source_searches = {
        anchor.connectivity_node_key: _source_side_search(
            anchor.connectivity_node_key,
            adjacency=adjacency,
            nodes_by_key=nodes_by_key,
            states_by_key=states_by_key,
            mode=selected_mode,
            source_bus_keys=source_bus_set,
            anchor_keys=frozenset(a.connectivity_node_key for a in anchors),
        )
        for anchor in base.source_anchors
    }
    live_bus_keys = {bus for _, buses, _ in source_searches.values() for bus in buses}
    backup_paths: list[BackupSupplyPath] = []
    for switch_key in blocked_open_switches:
        side_nodes = _switch_side_nodes(switch_key, adjacency=adjacency)
        if not any(side not in base_reachable for side in side_nodes):
            continue
        target_to_switch = _shortest_topology_path(
            target_key,
            is_goal=lambda key: key == switch_key,
            adjacency=adjacency,
            node_allowed=lambda key: key == switch_key or (
                key not in source_bus_set and _can_expand(
                    key, mode=selected_mode, nodes_by_key=nodes_by_key,
                    states_by_key=states_by_key,
                )
            ),
        )
        switch_to_bus = _shortest_topology_path(
            switch_key,
            is_goal=lambda key: (
                key in source_bus_set and key not in live_bus_keys
            ),
            adjacency=adjacency,
            excluded=frozenset(base_reachable - {switch_key}),
            node_allowed=lambda key: key not in live_bus_keys and not (
                selected_mode is TraceMode.DEFINITE
                and key in states_by_key
                and states_by_key[key].state is EquipmentState.UNKNOWN
            ),
        )
        if target_to_switch is None or switch_to_bus is None:
            continue
        target_nodes, target_edges = target_to_switch
        bus_nodes, bus_edges = switch_to_bus
        node_keys = (*target_nodes[:-1], *bus_nodes)
        edge_ids = (*target_edges, *bus_edges)
        open_switches = tuple(
            key
            for key in node_keys
            if key in states_by_key
            and states_by_key[key].state is EquipmentState.OPEN
        )
        opposite_feeder_id = next(
            (
                nodes_by_key[key].feeder_id
                for key in bus_nodes
                if nodes_by_key[key].feeder_id
                and nodes_by_key[key].feeder_id != target_feeder_id
            ),
            None,
        )
        backup_paths.append(
            BackupSupplyPath(
                source_bus_key=bus_nodes[-1],
                node_keys=node_keys,
                edge_ids=edge_ids,
                tie_switch_key=switch_key,
                switches_to_close=open_switches,
                opposite_feeder_id=opposite_feeder_id,
            )
        )

    extended_paths: list[TracePath] = []
    source_buses_seen = {
        key: SourceBus(key, station_id=nodes_by_key[key].station_id, name=nodes_by_key[key].name)
        for key in live_bus_keys
    }
    diagnostics = [d for d in base.diagnostics if d.code != "TRACE_PATHS_SUPPRESSED"]
    diagnostic_keys: set[tuple[str, str]] = set()
    def note(code: str, subject: NodeKey, message: str) -> None:
        identity = (code, subject.stable_id)
        if identity not in diagnostic_keys:
            diagnostic_keys.add(identity)
            diagnostics.append(Diagnostic(
                code=code, severity=DiagnosticSeverity.WARNING,
                subject=subject.stable_id, message=message, raw_target_id=target_key.raw_id,
            ))
    totals_by_anchor = dict(base.suppressed_path_counts_by_anchor)
    for path in base.paths:
        aid = path.source_anchor.connectivity_node_key.stable_id
        totals_by_anchor[aid] = totals_by_anchor.get(aid, 0) + 1
    for anchor, (parents, buses, blocked) in source_searches.items():
        aid = anchor.stable_id
        endpoints = buses or _unresolved_source_ends(anchor, parents)
        totals_by_anchor[aid] = totals_by_anchor.get(aid, 0) * len(endpoints)
        if not buses:
            reason = "upstream_switch_blocked" if blocked else "upstream_model_incomplete"
            note("TRACE_SOURCE_UNRESOLVED", anchor,
                 f"source interface reached; {reason}; expected_station={target_station or 'unknown'}; "
                 f"upstream_endpoints={','.join(k.raw_id for k in endpoints)}; "
                 f"blocked_devices={','.join(k.raw_id for k in blocked) or 'none'}")
    for path in base.paths:
        anchor_key = path.source_anchor.connectivity_node_key
        predecessors, buses, blocked = source_searches[anchor_key]
        crossed = tuple(sorted({
            nodes_by_key[key].feeder_id for key in path.node_keys
            if key.kind is NodeKind.EQUIPMENT
            and key.scope is NodeScope.DISTRIBUTION
            and target_feeder_id and nodes_by_key[key].feeder_id
            and nodes_by_key[key].feeder_id != target_feeder_id
        }))
        resolved = replace(path, expected_station_id=target_station, crossed_feeder_ids=crossed)
        if crossed:
            boundary = []
            previous_equipment = None
            previous_index = 0
            for index, key in enumerate(path.node_keys):
                if key.kind is not NodeKind.EQUIPMENT or key.scope is not NodeScope.DISTRIBUTION:
                    continue
                if previous_equipment is not None:
                    before = nodes_by_key[previous_equipment].feeder_id
                    after = nodes_by_key[key].feeder_id
                    if before and after and before != after:
                        connections = ",".join(
                            item.raw_id for item in path.node_keys[previous_index:index]
                            if item.kind is NodeKind.CONNECTIVITY_NODE
                        )
                        boundary.append(f"{previous_equipment.raw_id}->[{connections}]->{key.raw_id}")
                previous_equipment = key
                previous_index = index
            note("TRACE_CROSS_FEEDER_SOURCE", anchor_key,
                 f"current path crosses feeders={','.join(crossed)}; "
                 f"target_feeder={target_feeder_id}; boundary_devices={','.join(boundary)}")
        if not buses:
            for endpoint in _unresolved_source_ends(anchor_key, predecessors):
                upstream_nodes, upstream_edges = next(_iter_shortest_paths(anchor_key, endpoint, predecessors))
                node_keys = (*path.node_keys, *upstream_nodes[1:])
                assumed, unknown = _path_state_evidence(
                    node_keys, nodes_by_key=nodes_by_key, states_by_key=states_by_key,
                )
                extended_paths.append(replace(
                    resolved, node_keys=node_keys, edge_ids=(*path.edge_ids, *upstream_edges),
                    assumed_closed_switch_keys=assumed, unknown_switch_keys=unknown,
                    resolution_reason=("upstream_switch_blocked" if endpoint in blocked else "upstream_model_incomplete"),
                ))
        for bus_key in buses:
            bus_nodes, bus_edges = next(_iter_shortest_paths(anchor_key, bus_key, predecessors))
            node_keys = (*path.node_keys, *bus_nodes[1:])
            assumed, unknown = _path_state_evidence(
                node_keys, nodes_by_key=nodes_by_key, states_by_key=states_by_key,
            )
            resolved_bus = replace(
                resolved, node_keys=node_keys, edge_ids=(*path.edge_ids, *bus_edges),
                source_bus=source_buses_seen[bus_key],
                assumed_closed_switch_keys=assumed, unknown_switch_keys=unknown,
            )
            extended_paths.append(resolved_bus)
            if resolved_bus.ownership_status == "station_mismatch":
                note("TRACE_SOURCE_STATION_MISMATCH", bus_key,
                     f"actual_station={resolved_bus.source_bus.station_id}; "
                     f"expected_station={target_station}; interface={anchor_key.raw_id}")

    extended_paths = extended_paths[:max_paths]
    for path in extended_paths:
        aid = path.source_anchor.connectivity_node_key.stable_id
        totals_by_anchor[aid] -= 1
    suppressed_by_anchor = {key: value for key, value in totals_by_anchor.items() if value > 0}
    suppressed_count = sum(suppressed_by_anchor.values())
    if suppressed_count:
        diagnostics.append(Diagnostic(
            code="TRACE_PATHS_SUPPRESSED", severity=DiagnosticSeverity.INFO,
            subject=target_key.stable_id,
            message=f"{suppressed_count} additional source paths were not materialized",
        ))
    if blocked_open_switches and not backup_paths:
        diagnostics.append(
            Diagnostic(
                code="BACKUP_SUPPLY_UNAVAILABLE",
                severity=DiagnosticSeverity.INFO,
                subject=target_key.stable_id,
                message=(
                    f"{len(blocked_open_switches)} open switch(es) evaluated; "
                    "no substation bus is reachable as a backup source"
                ),
                raw_target_id=target_key.raw_id,
            )
        )
    return replace(
        base,
        paths=tuple(extended_paths),
        suppressed_path_count=suppressed_count,
        suppressed_path_counts_by_anchor=suppressed_by_anchor,
        source_buses=tuple(
            sorted(
                source_buses_seen.values(),
                key=lambda item: item.equipment_key.stable_id,
            )
        ),
        backup_paths=tuple(backup_paths),
        backup_evaluated_open_switch_count=len(blocked_open_switches),
        diagnostics=tuple(diagnostics),
    )


trace_sources = trace_source_paths
"""Convenience alias used by the business-diagram pipeline."""
