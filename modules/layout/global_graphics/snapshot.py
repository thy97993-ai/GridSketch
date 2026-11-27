from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace

from .model import (
    BoundaryPort,
    BoundarySide,
    ExternalAtomicNode,
    GlobalGraphicsInput,
    MacroIssue,
    MacroIssueCode,
    MacroNodeKind,
    MacroSnapshot,
    SourceChain,
    SourceLine,
    SourceStation,
    SourceTopologyNode,
    StationMacro,
    StructuralEdge,
    WorldBox,
    WorldPoint,
    XmlPath,
)
from .visual_connectivity import canonicalize_visual_endpoint_contacts

_EPSILON = 1e-8
_OUTWARD = {
    BoundarySide.LEFT: (-1.0, 0.0),
    BoundarySide.RIGHT: (1.0, 0.0),
    BoundarySide.TOP: (0.0, -1.0),
    BoundarySide.BOTTOM: (0.0, 1.0),
}


def _close(first: WorldPoint, second: WorldPoint, tolerance: float = 1e-6) -> bool:
    return math.dist(first, second) <= tolerance


def _inside(point: WorldPoint, bounds: WorldBox) -> bool:
    return (
        bounds[0] + _EPSILON < point[0] < bounds[2] - _EPSILON
        and bounds[1] + _EPSILON < point[1] < bounds[3] - _EPSILON
    )


def _inside_or_on(point: WorldPoint, bounds: WorldBox) -> bool:
    return (
        bounds[0] - _EPSILON <= point[0] <= bounds[2] + _EPSILON
        and bounds[1] - _EPSILON <= point[1] <= bounds[3] + _EPSILON
    )


def _local(point: WorldPoint, bounds: WorldBox) -> WorldPoint:
    return point[0] - bounds[0], point[1] - bounds[1]


def _shared_group(station_key: str, side: BoundarySide, point: WorldPoint) -> str:
    return f"{station_key}:{side.value}:{round(point[0], 8)}:{round(point[1], 8)}"


def _dominant_outward(
    points: tuple[WorldPoint, ...],
    endpoint_index: int,
) -> tuple[BoundarySide, WorldPoint]:
    endpoint = points[0] if endpoint_index == 0 else points[-1]
    candidates = points[1:] if endpoint_index == 0 else tuple(reversed(points[:-1]))
    adjacent = next((point for point in candidates if not _close(point, endpoint)), endpoint)
    dx = adjacent[0] - endpoint[0]
    dy = adjacent[1] - endpoint[1]
    if abs(dx) >= abs(dy):
        if dx >= 0.0:
            return BoundarySide.RIGHT, _OUTWARD[BoundarySide.RIGHT]
        return BoundarySide.LEFT, _OUTWARD[BoundarySide.LEFT]
    if dy >= 0.0:
        return BoundarySide.BOTTOM, _OUTWARD[BoundarySide.BOTTOM]
    return BoundarySide.TOP, _OUTWARD[BoundarySide.TOP]


def _device_atomic_key(paths: tuple[XmlPath, ...]) -> str:
    encoded = "|".join(".".join(str(index) for index in path) for path in paths)
    return f"device:{encoded}"


def _device_atomic_port(
    atomic_key: str,
    chain: SourceChain,
    terminal_point: WorldPoint,
    points: tuple[WorldPoint, ...],
    endpoint_index: int,
    source_bounds: WorldBox,
    width: float,
    height: float,
    config,
) -> BoundaryPort:
    center_x = (source_bounds[0] + source_bounds[2]) / 2.0
    center_y = (source_bounds[1] + source_bounds[3]) / 2.0
    macro_origin = (center_x - width / 2.0, center_y - height / 2.0)
    local = (
        terminal_point[0] - macro_origin[0],
        terminal_point[1] - macro_origin[1],
    )
    side, outward = _dominant_outward(points, endpoint_index)
    if side is BoundarySide.LEFT:
        stub = (-config.clearance - config.port_stub_length, local[1])
    elif side is BoundarySide.RIGHT:
        stub = (width + config.clearance + config.port_stub_length, local[1])
    elif side is BoundarySide.TOP:
        stub = (local[0], -config.clearance - config.port_stub_length)
    else:
        stub = (local[0], height + config.clearance + config.port_stub_length)
    return BoundaryPort(
        key=f"port:{atomic_key}:{chain.key}:{endpoint_index}",
        station_key=atomic_key,
        chain_key=chain.key,
        source_paths=chain.member_paths,
        local_point=local,
        side=side,
        outward_direction=outward,
        local_stub_end=stub,
        shared_group_key=_shared_group(atomic_key, side, terminal_point),
        evidence="device-terminal",
    )


def _segment_box_crossings(
    start: WorldPoint,
    end: WorldPoint,
    bounds: WorldBox,
) -> tuple[tuple[float, BoundarySide, WorldPoint], ...]:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    raw: list[tuple[float, BoundarySide, WorldPoint]] = []
    sides = (
        (BoundarySide.LEFT, bounds[0], dx, start[0], 1, bounds[1], bounds[3]),
        (BoundarySide.RIGHT, bounds[2], dx, start[0], 1, bounds[1], bounds[3]),
        (BoundarySide.TOP, bounds[1], dy, start[1], 0, bounds[0], bounds[2]),
        (BoundarySide.BOTTOM, bounds[3], dy, start[1], 0, bounds[0], bounds[2]),
    )
    for side, value, delta, origin, coordinate_index, low, high in sides:
        if abs(delta) <= _EPSILON:
            continue
        ratio = (value - origin) / delta
        if ratio < -_EPSILON or ratio > 1.0 + _EPSILON:
            continue
        ratio = max(0.0, min(1.0, ratio))
        point = (start[0] + ratio * dx, start[1] + ratio * dy)
        coordinate = point[coordinate_index]
        if low - _EPSILON <= coordinate <= high + _EPSILON:
            raw.append((ratio, side, point))

    grouped: dict[tuple[int, int, int], list[tuple[float, BoundarySide, WorldPoint]]] = defaultdict(list)
    for item in raw:
        grouped[
            (round(item[0] * 1e8), round(item[2][0] * 1e8), round(item[2][1] * 1e8))
        ].append(item)
    result: list[tuple[float, BoundarySide, WorldPoint]] = []
    for values in grouped.values():
        if len(values) == 1:
            result.append(values[0])
            continue
        # At a corner use the side crossed by the dominant segment component.
        ranked = sorted(
            values,
            key=lambda item: (
                -(abs(dx) if item[1] in {BoundarySide.LEFT, BoundarySide.RIGHT} else abs(dy)),
                item[1].value,
            ),
        )
        result.append(ranked[0])
    return tuple(sorted(result, key=lambda item: (item[0], item[1].value)))


def _route_station_crossings(
    points: tuple[WorldPoint, ...],
    bounds: WorldBox,
) -> tuple[tuple[BoundarySide, WorldPoint], ...]:
    values: list[tuple[BoundarySide, WorldPoint]] = []
    for start, end in zip(points, points[1:]):
        start_inside = _inside(start, bounds)
        end_inside = _inside(end, bounds)
        crossings = _segment_box_crossings(start, end, bounds)
        for ratio, side, point in crossings:
            boundary_to_outside = (
                ratio <= _EPSILON
                and _inside_or_on(start, bounds)
                and not _inside_or_on(end, bounds)
            ) or (
                ratio >= 1.0 - _EPSILON
                and _inside_or_on(end, bounds)
                and not _inside_or_on(start, bounds)
            )
            if start_inside != end_inside or boundary_to_outside or (start_inside and end_inside):
                values.append((side, point))
    unique: dict[tuple[str, int, int], tuple[BoundarySide, WorldPoint]] = {}
    for side, point in values:
        unique[(side.value, round(point[0] * 1e8), round(point[1] * 1e8))] = (side, point)
    return tuple(sorted(unique.values(), key=lambda item: (item[1][0], item[1][1], item[0].value)))


def _ordered_chain_points(
    chain: SourceChain,
    line_by_path: dict[XmlPath, SourceLine],
    node_by_key: dict[str, SourceTopologyNode],
) -> tuple[WorldPoint, ...]:
    if chain.points:
        return chain.points
    routes = [line_by_path[path].points for path in dict.fromkeys(chain.member_paths) if path in line_by_path]
    if not routes:
        return ()
    start_node = node_by_key.get(chain.endpoint_node_keys[0])
    current = start_node.point if start_node is not None else routes[0][0]
    result: list[WorldPoint] = []
    remaining = list(routes)
    while remaining:
        ranked: list[tuple[float, int, bool]] = []
        for index, route in enumerate(remaining):
            if not route:
                continue
            ranked.append((math.dist(current, route[0]), index, False))
            ranked.append((math.dist(current, route[-1]), index, True))
        if not ranked:
            break
        distance, index, reverse = min(ranked)
        if result and distance > 1e-6:
            return ()
        route = remaining.pop(index)
        oriented = tuple(reversed(route)) if reverse else route
        if result and _close(result[-1], oriented[0]):
            result.extend(oriented[1:])
        else:
            result.extend(oriented)
        current = result[-1]
    return tuple(result)


def _ports_for_chain(
    chain: SourceChain,
    points: tuple[WorldPoint, ...],
    stations: tuple[SourceStation, ...],
    config,
) -> tuple[BoundaryPort, ...]:
    ports: list[BoundaryPort] = []
    for station in stations:
        crossings = _route_station_crossings(points, station.bounds)
        if len(crossings) != 1:
            continue
        side, world_point = crossings[0]
        local = _local(world_point, station.bounds)
        outward = _OUTWARD[side]
        stub = (
            local[0] + outward[0] * config.port_stub_length,
            local[1] + outward[1] * config.port_stub_length,
        )
        ports.append(
            BoundaryPort(
                key=f"port:{station.key}:{chain.key}",
                station_key=station.key,
                chain_key=chain.key,
                source_paths=chain.member_paths,
                local_point=local,
                side=side,
                outward_direction=outward,
                local_stub_end=stub,
                shared_group_key=_shared_group(station.key, side, world_point),
                evidence="boundary-crossing",
            )
        )
    return tuple(sorted(ports, key=lambda item: item.key))


def _single_line_terminal_bridge_port(
    chain: SourceChain,
    points: tuple[WorldPoint, ...],
    endpoint_nodes: tuple[SourceTopologyNode | None, ...],
    station: SourceStation,
    config,
) -> BoundaryPort | None:
    """Bind a declared station endpoint whose visible main edge starts outside.

    single_line exports render the short station-to-line bridge in
    station-boundary-previews, while the registered main-edge geometry begins
    just beyond the room frame.  Topology is still explicit through the
    source/target node and its station_id; keep the main-edge terminal as the
    movable port so the rigid preview stub and rewritten route meet exactly.
    """

    if not chain.key.startswith("single-line-chain:"):
        return None
    candidates: list[tuple[int, SourceTopologyNode, WorldPoint, BoundarySide]] = []
    for endpoint_index, node in enumerate(endpoint_nodes):
        if node is None or node.station_id != station.station_id:
            continue
        terminal = points[0] if endpoint_index == 0 else points[-1]
        if _inside_or_on(terminal, station.bounds):
            continue
        crossings = _route_station_crossings(
            (node.point, terminal),
            station.bounds,
        )
        if len(crossings) != 1:
            continue
        side, _boundary = crossings[0]
        candidates.append((endpoint_index, node, terminal, side))
    if len(candidates) != 1:
        return None
    _endpoint_index, _node, terminal, side = candidates[0]
    local = _local(terminal, station.bounds)
    outward = _OUTWARD[side]
    stub = (
        local[0] + outward[0] * config.port_stub_length,
        local[1] + outward[1] * config.port_stub_length,
    )
    return BoundaryPort(
        key=f"port:{station.key}:{chain.key}",
        station_key=station.key,
        chain_key=chain.key,
        source_paths=chain.member_paths,
        local_point=local,
        side=side,
        outward_direction=outward,
        local_stub_end=stub,
        shared_group_key=_shared_group(station.key, side, terminal),
        evidence="single-line-explicit-terminal-bridge",
    )


def _reference_strength(
    chain: SourceChain,
    station: SourceStation | None,
    node: SourceTopologyNode | None,
) -> int:
    if station is not None:
        mutual = bool(station.object_ids & chain.glink_refs) and bool(
            chain.object_ids & station.glink_refs
        )
        one_way = bool(station.object_ids & chain.glink_refs) or bool(
            chain.object_ids & station.glink_refs
        )
        if mutual:
            return 3
        if one_way:
            return 2
    if node is not None:
        mutual = bool(node.object_ids & chain.glink_refs) and bool(
            chain.object_ids & node.glink_refs
        )
        if mutual:
            return 3
        if node.station_id or node.key in chain.endpoint_node_keys:
            return 1
    return 0


def canonicalize_device_terminal_slivers(
    source: GlobalGraphicsInput,
) -> GlobalGraphicsInput:
    """Absorb sub-resolution dangling terminal gaps into their real chain.

    Competition exports can place a line endpoint a few 1e-5 world units away
    from the referenced device terminal.  The topology intentionally preserves
    that tiny edge, but global layout must not turn it into an independent
    feeder and move the free endpoint away from the device.
    """

    tolerance = max(1e-6, source.config.track_spacing * 1e-3)
    node_by_key = {item.key: item for item in source.topology_nodes}

    def length(chain: SourceChain) -> float:
        return sum(math.dist(first, second) for first, second in zip(chain.points, chain.points[1:]))

    def device_owner(node_key: str) -> tuple[XmlPath, ...] | None:
        node = node_by_key.get(node_key)
        if (
            node is None
            or node.kind is not MacroNodeKind.EXTERNAL_DEVICE
            or not node.member_paths
        ):
            return None
        return node.member_paths

    chains = {item.key: item for item in source.chains}
    removed: set[str] = set()
    slivers = tuple(
        chain
        for chain in sorted(source.chains, key=lambda item: item.key)
        if 0.0 < length(chain) <= tolerance and len(chain.points) >= 2
    )
    for original_sliver in slivers:
        if original_sliver.key in removed:
            continue
        sliver = chains[original_sliver.key]
        endpoints = tuple(
            (index, key, device_owner(key))
            for index, key in enumerate(sliver.endpoint_node_keys)
        )
        device_endpoints = [item for item in endpoints if item[2] is not None]
        if len(device_endpoints) != 1:
            continue
        device_index, _device_key, owner = device_endpoints[0]
        other_node = node_by_key.get(sliver.endpoint_node_keys[1 - device_index])
        if (
            other_node is None
            or other_node.kind is not MacroNodeKind.EXTERNAL_ENDPOINT
            or other_node.member_paths
        ):
            continue
        sliver_device_point = (
            sliver.points[0] if device_index == 0 else sliver.points[-1]
        )
        candidates: list[tuple[float, str, int]] = []
        sliver_paths = set(sliver.member_paths)
        for candidate in chains.values():
            if candidate.key == sliver.key or candidate.key in removed:
                continue
            if length(candidate) <= tolerance or not sliver_paths.intersection(candidate.member_paths):
                continue
            for endpoint_index, endpoint_key in enumerate(candidate.endpoint_node_keys):
                if device_owner(endpoint_key) != owner:
                    continue
                terminal_point = (
                    candidate.points[0]
                    if endpoint_index == 0
                    else candidate.points[-1]
                )
                if _close(terminal_point, sliver_device_point, tolerance):
                    candidates.append((-length(candidate), candidate.key, endpoint_index))
        if not candidates:
            continue
        _negative_length, target_key, target_device_index = min(candidates)
        target = chains[target_key]
        sliver_from_device = (
            sliver.points
            if device_index == 0
            else tuple(reversed(sliver.points))
        )
        if target_device_index == 0:
            extension_to_device = tuple(reversed(sliver_from_device))
            merged_points = extension_to_device[:-1] + target.points
        else:
            merged_points = target.points + sliver_from_device[1:]
        chains[target_key] = replace(
            target,
            member_paths=tuple(dict.fromkeys(target.member_paths + sliver.member_paths)),
            object_ids=target.object_ids | sliver.object_ids,
            glink_refs=target.glink_refs | sliver.glink_refs,
            reference_conflict=target.reference_conflict or sliver.reference_conflict,
            points=merged_points,
        )
        removed.add(sliver.key)

    canonical_chains = tuple(
        sorted(
            (chain for key, chain in chains.items() if key not in removed),
            key=lambda item: item.key,
        )
    )
    path_to_chains: dict[XmlPath, list[str]] = defaultdict(list)
    for chain in canonical_chains:
        for path in dict.fromkeys(chain.member_paths):
            path_to_chains[path].append(chain.key)
    lines = tuple(
        replace(
            line,
            chain_keys=tuple(sorted(path_to_chains.get(line.path, ()))),
        )
        for line in source.lines
    )
    return replace(source, lines=lines, chains=canonical_chains)


def build_macro_snapshot(source: GlobalGraphicsInput) -> MacroSnapshot:
    source = canonicalize_visual_endpoint_contacts(source)
    source = canonicalize_device_terminal_slivers(source)
    line_by_path = {item.path: item for item in source.lines}
    node_by_key = {item.key: item for item in source.topology_nodes}
    station_by_id = {item.station_id: item for item in source.stations}
    station_by_key = {item.key: item for item in source.stations}
    issues: list[MacroIssue] = []
    ports_by_station: dict[str, list[BoundaryPort]] = defaultdict(list)
    ports_by_atomic: dict[str, list[BoundaryPort]] = defaultdict(list)
    atomic_by_key: dict[str, ExternalAtomicNode] = {}
    edges: list[StructuralEdge] = []

    for line in source.lines:
        if not line.chain_keys:
            issues.append(
                MacroIssue(
                    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                    f"line:{line.svg_id}",
                    "line has no reference-backed logical chain",
                    tuple(sorted(line.object_ids)),
                    (line.path,),
                )
            )

    for chain in sorted(source.chains, key=lambda item: item.key):
        if chain.reference_conflict:
            issues.append(
                MacroIssue(
                    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                    chain.key,
                    "logical chain has conflicting references",
                    tuple(sorted(chain.object_ids)),
                    chain.member_paths,
                )
            )
            continue
        points = _ordered_chain_points(chain, line_by_path, node_by_key)
        if len(points) < 2:
            issues.append(
                MacroIssue(
                    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                    chain.key,
                    "logical chain geometry is discontinuous",
                    tuple(sorted(chain.object_ids)),
                    chain.member_paths,
                )
            )
            continue

        endpoint_nodes = tuple(node_by_key.get(key) for key in chain.endpoint_node_keys)
        # Station-internal geometry is rigid content of the macro and must not
        # become an external atomic node or a global structural edge. Endpoint
        # ownership wins even when a decorative source dogleg briefly leaves
        # and re-enters the room outline.
        if any(
            all(_inside_or_on(point, station.bounds) for point in points)
            or all(
                node is not None
                and (
                    node.station_id == station.station_id
                    or _inside_or_on(node.point, station.bounds)
                )
                for node in endpoint_nodes
            )
            for station in source.stations
        ):
            continue
        if _close(points[0], points[-1]):
            # A closed graphical backtrack has no pair of macro terminals.
            continue

        eligible_station_keys: set[str] = {
            station_by_id[node.station_id].key
            for node in endpoint_nodes
            if node is not None and node.station_id in station_by_id
        }
        for station in source.stations:
            if _reference_strength(chain, station, None) > 0:
                eligible_station_keys.add(station.key)
            if any(
                node is not None and _inside(node.point, station.bounds)
                for node in endpoint_nodes
            ):
                eligible_station_keys.add(station.key)
            if _inside(points[0], station.bounds) or _inside(points[-1], station.bounds):
                eligible_station_keys.add(station.key)

        chain_ports = _ports_for_chain(chain, points, source.stations, source.config)
        port_by_station: dict[str, BoundaryPort] = {}
        for station in source.stations:
            crossings = _route_station_crossings(points, station.bounds)
            if station.key not in eligible_station_keys:
                if crossings:
                    issues.append(
                        MacroIssue(
                            MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                            f"{chain.key}:{station.key}",
                            "geometry crosses a station without reference support",
                            tuple(sorted(chain.object_ids | station.object_ids)),
                            chain.member_paths,
                        )
                    )
                continue
            if len(crossings) > 1:
                issues.append(
                    MacroIssue(
                        MacroIssueCode.BOUNDARY_PORT_AMBIGUOUS,
                        f"{chain.key}:{station.key}",
                        "one logical chain crosses the same station boundary more than once",
                        tuple(sorted(chain.object_ids | station.object_ids)),
                        chain.member_paths,
                    )
                )
                continue
            port = next((item for item in chain_ports if item.station_key == station.key), None)
            if port is None:
                port = _single_line_terminal_bridge_port(
                    chain,
                    points,
                    endpoint_nodes,
                    station,
                    source.config,
                )
            if port is not None:
                evidence = _reference_strength(chain, station, None)
                if evidence == 0 and any(
                    node is not None and node.station_id == station.station_id
                    for node in endpoint_nodes
                ):
                    evidence = 1
                port = BoundaryPort(
                    port.key,
                    port.station_key,
                    port.chain_key,
                    port.source_paths,
                    port.local_point,
                    port.side,
                    port.outward_direction,
                    port.local_stub_end,
                    port.shared_group_key,
                    f"reference-weight:{evidence}",
                )
                ports_by_station[station.key].append(port)
                port_by_station[station.key] = port

        terminals: list[tuple[str, str | None, int]] = []
        for endpoint_index, node in enumerate(endpoint_nodes):
            terminal_point = points[0] if endpoint_index == 0 else points[-1]
            if node is None:
                terminals.append(("", None, 0))
                continue
            station = station_by_id.get(node.station_id or "")
            if station is None:
                geometric_stations = [
                    item
                    for item in source.stations
                    if item.key in port_by_station
                    and (
                        _inside_or_on(node.point, item.bounds)
                        or _inside_or_on(terminal_point, item.bounds)
                    )
                ]
                if len(geometric_stations) == 1:
                    station = geometric_stations[0]
            if station is not None and station.key in port_by_station:
                port = port_by_station[station.key]
                terminals.append(
                    (
                        station.key,
                        port.key,
                        max(1, _reference_strength(chain, station, node)),
                    )
                )
                continue
            size = source.config.track_spacing * 2.0
            node_matches_geometry = _close(
                node.point,
                terminal_point,
                max(1e-6, source.config.track_spacing * 1e-3),
            )
            bounds = node.bounds if node_matches_geometry else None
            width = bounds[2] - bounds[0] if bounds is not None else size
            height = bounds[3] - bounds[1] if bounds is not None else size
            width = max(width, size)
            height = max(height, size)
            atomic_key = (
                _device_atomic_key(node.member_paths)
                if node_matches_geometry
                and node.kind is MacroNodeKind.EXTERNAL_DEVICE
                and node.member_paths
                else node.key
                if node_matches_geometry
                else f"{node.key}@{chain.key}:{endpoint_index}"
            )
            atomic = ExternalAtomicNode(
                atomic_key,
                (
                    MacroNodeKind.EXTERNAL_ENDPOINT
                    if node.kind is MacroNodeKind.EXTERNAL_DEVICE and bounds is None
                    else node.kind
                ),
                width,
                height,
                (
                    ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
                    if bounds is not None
                    else terminal_point
                ),
                node.member_paths if node_matches_geometry else (),
                node.object_ids,
                node.glink_refs,
                (),
                bounds,
            )
            existing = atomic_by_key.get(atomic_key)
            if existing is None:
                atomic_by_key[atomic_key] = atomic
            else:
                atomic_by_key[atomic_key] = replace(
                    existing,
                    object_ids=existing.object_ids | node.object_ids,
                    glink_refs=existing.glink_refs | node.glink_refs,
                )
            port = None
            if bounds is not None and node.kind is MacroNodeKind.EXTERNAL_DEVICE:
                port = _device_atomic_port(
                    atomic_key,
                    chain,
                    terminal_point,
                    points,
                    endpoint_index,
                    bounds,
                    width,
                    height,
                    source.config,
                )
                ports_by_atomic[atomic_key].append(port)
            terminals.append(
                (
                    atomic_key,
                    port.key if port is not None else None,
                    max(1, _reference_strength(chain, None, node)),
                )
            )

        if len(terminals) != 2 or not all(item[0] for item in terminals) or terminals[0][0] == terminals[1][0]:
            issues.append(
                MacroIssue(
                    MacroIssueCode.STRUCTURAL_GRAPH_INCOMPLETE,
                    chain.key,
                    "logical chain did not resolve to two distinct structural terminals",
                    tuple(sorted(chain.object_ids)),
                    chain.member_paths,
                )
            )
            continue
        edges.append(
            StructuralEdge(
                key=f"edge:{chain.key}",
                start_node=terminals[0][0],
                end_node=terminals[1][0],
                start_port=terminals[0][1],
                end_port=terminals[1][1],
                chain_key=chain.key,
                member_paths=chain.member_paths,
                evidence_weight=min(3, max(terminals[0][2], terminals[1][2])),
            )
        )

    station_macros = tuple(
        StationMacro(
            station.key,
            station.station_id,
            station.width,
            station.height,
            station.member_paths,
            tuple(sorted(ports_by_station.get(station.key, ()), key=lambda item: item.key)),
            station.object_ids,
            station.glink_refs,
        )
        for station in sorted(source.stations, key=lambda item: item.key)
    )
    atomic_nodes = tuple(
        replace(
            node,
            ports=tuple(
                sorted(ports_by_atomic.get(node.key, ()), key=lambda item: item.key)
            ),
        )
        for node in sorted(atomic_by_key.values(), key=lambda item: item.key)
    )
    return MacroSnapshot(
        stations=station_macros,
        atomic_nodes=atomic_nodes,
        edges=tuple(sorted(edges, key=lambda item: item.key)),
        issues=tuple(sorted(issues, key=lambda item: (item.code.value, item.key, item.detail))),
    )
