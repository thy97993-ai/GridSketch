from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .model import (
    CancelCheck,
    GlobalNodeMutation,
    GlobalRestorationCancelled,
    GlobalRestorationFailure,
    GlobalRouteMutation,
    MacroLayoutConfig,
    MacroLayoutSession,
    MacroNodeKind,
    MacroRoute,
    RestorationIssue,
    RestorationIssueCode,
    WorldBox,
    WorldPoint,
    XmlPath,
)

_EPSILON = 1e-6


@dataclass(frozen=True, slots=True)
class RigidGeometrySample:
    path: XmlPath
    points: tuple[WorldPoint, ...]


@dataclass(frozen=True, slots=True)
class RestorableNode:
    node_key: str
    kind: MacroNodeKind
    source_bounds: WorldBox
    target_bounds: WorldBox
    owner_paths: tuple[XmlPath, ...]
    rigid_samples: tuple[RigidGeometrySample, ...]
    object_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RestorationObstacle:
    key: str
    owner_node_key: str | None
    bounds: WorldBox
    clearance: float


@dataclass(frozen=True, slots=True)
class RestorableMember:
    path: XmlPath
    reversed: bool
    source_interval: tuple[float, float]
    source_points: tuple[WorldPoint, ...]
    document_order: int


@dataclass(frozen=True, slots=True)
class TerminalFragment:
    node_key: str
    points: tuple[WorldPoint, ...]


@dataclass(frozen=True, slots=True)
class RestorableChain:
    chain_key: str
    edge_key: str
    start_node_key: str
    end_node_key: str
    members: tuple[RestorableMember, ...]
    source_points: tuple[WorldPoint, ...]
    start_terminal: TerminalFragment
    end_terminal: TerminalFragment
    macro_route: MacroRoute


@dataclass(frozen=True, slots=True)
class RestorationInput:
    session: MacroLayoutSession
    nodes: tuple[RestorableNode, ...]
    chains: tuple[RestorableChain, ...]
    obstacles: tuple[RestorationObstacle, ...]
    config: MacroLayoutConfig


@dataclass(frozen=True, slots=True)
class RouteFragmentWrite:
    chain_key: str
    path: XmlPath
    source_interval: tuple[float, float]
    points: tuple[WorldPoint, ...]
    reversed: bool


@dataclass(frozen=True, slots=True)
class RouteGeometryCheck:
    chain_key: str
    crossings: int
    bends: int
    length: float


@dataclass(frozen=True, slots=True)
class GlobalRestorationPlan:
    node_translations: tuple[GlobalNodeMutation, ...]
    route_writes: tuple[RouteFragmentWrite, ...]
    expected_routes: tuple[GlobalRouteMutation, ...]
    route_checks: tuple[RouteGeometryCheck, ...]
    route_issues: tuple[RestorationIssue, ...]
    warnings: tuple[str, ...]


def _fail(
    code: RestorationIssueCode,
    key: str,
    detail: str,
    *,
    object_ids: tuple[str, ...] = (),
    paths: tuple[XmlPath, ...] = (),
) -> None:
    raise GlobalRestorationFailure(
        RestorationIssue(code, key, detail, object_ids, paths)
    )


def _box_size(bounds: WorldBox) -> tuple[float, float]:
    return bounds[2] - bounds[0], bounds[3] - bounds[1]


def _same(first: WorldPoint, second: WorldPoint) -> bool:
    return (
        abs(first[0] - second[0]) <= _EPSILON
        and abs(first[1] - second[1]) <= _EPSILON
    )


def _translated(
    points: tuple[WorldPoint, ...],
    mutation: GlobalNodeMutation,
) -> tuple[WorldPoint, ...]:
    return tuple((point[0] + mutation.dx, point[1] + mutation.dy) for point in points)


def _normalize(points: tuple[WorldPoint, ...]) -> tuple[WorldPoint, ...]:
    result: list[WorldPoint] = []
    for point in points:
        if not result or not _same(result[-1], point):
            result.append(point)
    return tuple(result)


def _route_length(points: tuple[WorldPoint, ...]) -> float:
    return sum(math.dist(first, second) for first, second in zip(points, points[1:]))


def _direction(first: WorldPoint, second: WorldPoint) -> str | None:
    if _same(first, second):
        return None
    if abs(first[0] - second[0]) <= _EPSILON:
        return "V"
    if abs(first[1] - second[1]) <= _EPSILON:
        return "H"
    return None


def _bends(points: tuple[WorldPoint, ...]) -> int:
    directions = [
        _direction(first, second)
        for first, second in zip(points, points[1:])
    ]
    return sum(
        first is not None and second is not None and first != second
        for first, second in zip(directions, directions[1:])
    )


def _expand(bounds: WorldBox, clearance: float) -> WorldBox:
    return (
        bounds[0] - clearance,
        bounds[1] - clearance,
        bounds[2] + clearance,
        bounds[3] + clearance,
    )


def _boxes_overlap(first: WorldBox, second: WorldBox) -> bool:
    return not (
        first[2] <= second[0] + _EPSILON
        or second[2] <= first[0] + _EPSILON
        or first[3] <= second[1] + _EPSILON
        or second[3] <= first[1] + _EPSILON
    )


def _segment_enters_box(
    start: WorldPoint,
    end: WorldPoint,
    bounds: WorldBox,
) -> bool:
    direction = _direction(start, end)
    if direction == "H":
        y = start[1]
        return (
            bounds[1] + _EPSILON < y < bounds[3] - _EPSILON
            and min(start[0], end[0]) < bounds[2] - _EPSILON
            and max(start[0], end[0]) > bounds[0] + _EPSILON
        )
    if direction == "V":
        x = start[0]
        return (
            bounds[0] + _EPSILON < x < bounds[2] - _EPSILON
            and min(start[1], end[1]) < bounds[3] - _EPSILON
            and max(start[1], end[1]) > bounds[1] + _EPSILON
        )
    return True


def _collinear_overlap(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> float:
    direction = _direction(first_start, first_end)
    if direction is None or direction != _direction(second_start, second_end):
        return 0.0
    if direction == "H":
        if abs(first_start[1] - second_start[1]) > _EPSILON:
            return 0.0
        return max(
            0.0,
            min(max(first_start[0], first_end[0]), max(second_start[0], second_end[0]))
            - max(min(first_start[0], first_end[0]), min(second_start[0], second_end[0])),
        )
    if abs(first_start[0] - second_start[0]) > _EPSILON:
        return 0.0
    return max(
        0.0,
        min(max(first_start[1], first_end[1]), max(second_start[1], second_end[1]))
        - max(min(first_start[1], first_end[1]), min(second_start[1], second_end[1])),
    )


def _proper_crossing(
    first_start: WorldPoint,
    first_end: WorldPoint,
    second_start: WorldPoint,
    second_end: WorldPoint,
) -> bool:
    first_direction = _direction(first_start, first_end)
    second_direction = _direction(second_start, second_end)
    if {first_direction, second_direction} != {"H", "V"}:
        return False
    horizontal = (
        (first_start, first_end)
        if first_direction == "H"
        else (second_start, second_end)
    )
    vertical = (
        (first_start, first_end)
        if first_direction == "V"
        else (second_start, second_end)
    )
    x = vertical[0][0]
    y = horizontal[0][1]
    return (
        min(horizontal[0][0], horizontal[1][0]) + _EPSILON
        < x
        < max(horizontal[0][0], horizontal[1][0]) - _EPSILON
        and min(vertical[0][1], vertical[1][1]) + _EPSILON
        < y
        < max(vertical[0][1], vertical[1][1]) - _EPSILON
    )


def _point_at_distance(
    points: tuple[WorldPoint, ...],
    target: float,
) -> WorldPoint:
    if not points:
        raise ValueError("empty route")
    running = 0.0
    for start, end in zip(points, points[1:]):
        length = math.dist(start, end)
        if running + length >= target - _EPSILON:
            if length <= _EPSILON:
                return start
            ratio = max(0.0, min(1.0, (target - running) / length))
            return (
                start[0] + (end[0] - start[0]) * ratio,
                start[1] + (end[1] - start[1]) * ratio,
            )
        running += length
    return points[-1]


def _route_slice(
    points: tuple[WorldPoint, ...],
    start_distance: float,
    end_distance: float,
) -> tuple[WorldPoint, ...]:
    reverse = end_distance < start_distance
    low, high = sorted((start_distance, end_distance))
    values: list[WorldPoint] = [_point_at_distance(points, low)]
    running = 0.0
    for start, end in zip(points, points[1:]):
        running += math.dist(start, end)
        if low + _EPSILON < running < high - _EPSILON:
            values.append(end)
    values.append(_point_at_distance(points, high))
    normalized = _normalize(tuple(values))
    return tuple(reversed(normalized)) if reverse else normalized


def _split_route_by_weights(
    points: tuple[WorldPoint, ...],
    weights: tuple[float, ...],
) -> tuple[tuple[WorldPoint, ...], ...]:
    if not weights:
        return ()
    total_length = _route_length(points)
    total_weight = sum(max(weight, _EPSILON) for weight in weights)
    boundaries = [0.0]
    running = 0.0
    for weight in weights[:-1]:
        running += max(weight, _EPSILON)
        boundaries.append(total_length * running / total_weight)
    boundaries.append(total_length)
    return tuple(
        _route_slice(points, start, end)
        for start, end in zip(boundaries, boundaries[1:])
    )


def _path_is_ancestor(first: XmlPath, second: XmlPath) -> bool:
    return len(first) <= len(second) and second[: len(first)] == first


def _node_translations(
    source: RestorationInput,
    cancel_check: CancelCheck,
) -> tuple[GlobalNodeMutation, ...]:
    seen_keys: set[str] = set()
    claimed: list[tuple[XmlPath, str]] = []
    result: list[GlobalNodeMutation] = []
    for node in sorted(source.nodes, key=lambda item: item.node_key):
        if cancel_check():
            raise GlobalRestorationCancelled()
        if node.node_key in seen_keys:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                node.node_key,
                "恢复输入包含重复节点键",
                object_ids=node.object_ids,
            )
        seen_keys.add(node.node_key)
        source_size = _box_size(node.source_bounds)
        target_size = _box_size(node.target_bounds)
        if any(
            abs(first - second) > _EPSILON
            for first, second in zip(source_size, target_size)
        ):
            _fail(
                RestorationIssueCode.RESTORE_TARGET_SIZE_MISMATCH,
                node.node_key,
                "目标节点尺寸与源图不一致，恢复阶段禁止缩放或旋转",
                object_ids=node.object_ids,
                paths=node.owner_paths,
            )
        if node.kind in {MacroNodeKind.STATION, MacroNodeKind.EXTERNAL_DEVICE} and not node.owner_paths:
            _fail(
                RestorationIssueCode.RESTORE_OWNER_AMBIGUOUS,
                node.node_key,
                "有面积节点缺少唯一恢复所有者",
                object_ids=node.object_ids,
            )
        unique_paths = tuple(sorted(set(node.owner_paths)))
        if len(unique_paths) != len(node.owner_paths):
            _fail(
                RestorationIssueCode.RESTORE_OWNER_AMBIGUOUS,
                node.node_key,
                "节点重复声明同一恢复所有者路径",
                paths=node.owner_paths,
            )
        for path in unique_paths:
            for other_path, other_key in claimed:
                if _path_is_ancestor(path, other_path) or _path_is_ancestor(other_path, path):
                    _fail(
                        RestorationIssueCode.RESTORE_OWNER_AMBIGUOUS,
                        node.node_key,
                        f"节点 {node.node_key} 与 {other_key} 的所有者路径发生嵌套冲突",
                        paths=(path, other_path),
                    )
            claimed.append((path, node.node_key))
        result.append(
            GlobalNodeMutation(
                node.node_key,
                unique_paths,
                node.target_bounds[0] - node.source_bounds[0],
                node.target_bounds[1] - node.source_bounds[1],
                node.source_bounds,
                node.target_bounds,
            )
        )
    return tuple(result)


def _build_chain_routes(
    source: RestorationInput,
    translations: tuple[GlobalNodeMutation, ...],
    cancel_check: CancelCheck,
) -> tuple[tuple[GlobalRouteMutation, ...], tuple[RouteFragmentWrite, ...]]:
    translation_by_key = {item.node_key: item for item in translations}
    session_routes = {
        (item.chain_key, item.edge_key): item
        for item in source.session.routing.routes
    }
    expected: list[GlobalRouteMutation] = []
    writes: list[RouteFragmentWrite] = []
    seen_chains: set[str] = set()
    for chain in sorted(source.chains, key=lambda item: item.chain_key):
        if cancel_check():
            raise GlobalRestorationCancelled()
        if chain.chain_key in seen_chains:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "恢复输入包含重复线路链",
            )
        seen_chains.add(chain.chain_key)
        session_route = session_routes.get((chain.chain_key, chain.edge_key))
        if session_route is None or session_route != chain.macro_route:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "线路链没有唯一匹配的宏节点路线",
                paths=tuple(member.path for member in chain.members),
            )
        start_mutation = translation_by_key.get(chain.start_terminal.node_key)
        end_mutation = translation_by_key.get(chain.end_terminal.node_key)
        if start_mutation is None or end_mutation is None:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "线路链终端缺少节点平移记录",
            )
        start_terminal = _translated(chain.start_terminal.points, start_mutation)
        end_terminal = _translated(chain.end_terminal.points, end_mutation)
        if not start_terminal or not end_terminal:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "线路链终端片段为空",
            )
        macro_points = chain.macro_route.points
        shared_prefix = chain.macro_route.shared_prefix
        shared_stubs = chain.macro_route.shared_stubs or (
            (shared_prefix,) if shared_prefix else ()
        )
        if macro_points and _same(macro_points[0], start_terminal[-1]) and _same(
            macro_points[-1], end_terminal[-1]
        ):
            oriented_macro = macro_points
        elif macro_points and _same(macro_points[-1], start_terminal[-1]) and _same(
            macro_points[0], end_terminal[-1]
        ):
            oriented_macro = tuple(reversed(macro_points))
            shared_prefix = tuple(reversed(shared_prefix))
        else:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "宏节点路线端点与移动后的具体端口不一致",
                paths=tuple(member.path for member in chain.members),
            )
        complete = _normalize(
            start_terminal + oriented_macro + tuple(reversed(end_terminal))
        )
        if len(complete) < 2 or not chain.members:
            _fail(
                RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
                chain.chain_key,
                "线路链缺少完整路线或原线路成员",
            )
        expected.append(
            GlobalRouteMutation(
                chain.chain_key,
                tuple(member.path for member in chain.members),
                complete,
                shared_prefix,
                False,
                shared_stubs,
            )
        )
        weights = tuple(
            max(_route_length(member.source_points), _EPSILON)
            for member in chain.members
        )
        assigned = _split_route_by_weights(complete, weights)
        for member, points in zip(chain.members, assigned):
            writes.append(
                RouteFragmentWrite(
                    chain.chain_key,
                    member.path,
                    member.source_interval,
                    points,
                    member.reversed,
                )
            )
    ordered_writes = sorted(
        writes,
        key=lambda item: (
            item.path,
            min(item.source_interval),
            max(item.source_interval),
            item.chain_key,
        ),
    )
    for previous, current in zip(ordered_writes, ordered_writes[1:]):
        if previous.path != current.path:
            continue
        previous_low, previous_high = sorted(previous.source_interval)
        current_low, current_high = sorted(current.source_interval)
        if current_low >= previous_high - _EPSILON:
            continue
        exact_interval = (
            abs(previous_low - current_low) <= _EPSILON
            and abs(previous_high - current_high) <= _EPSILON
        )
        previous_points = (
            tuple(reversed(previous.points)) if previous.reversed else previous.points
        )
        current_points = (
            tuple(reversed(current.points)) if current.reversed else current.points
        )
        same_route = len(previous_points) == len(current_points) and all(
            _same(first, second)
            for first, second in zip(previous_points, current_points)
        )
        if not exact_interval or not same_route:
            _fail(
                RestorationIssueCode.RESTORE_ROUTE_INTERVAL_CONFLICT,
                current.chain_key,
                "同一原线路图元区间收到互相冲突的恢复路线",
                paths=(current.path,),
            )
    return tuple(expected), tuple(ordered_writes)


def _check_node_collisions(source: RestorationInput) -> None:
    nodes = [
        node
        for node in source.nodes
        if _box_size(node.target_bounds)[0] > _EPSILON
        and _box_size(node.target_bounds)[1] > _EPSILON
    ]
    for index, first in enumerate(sorted(nodes, key=lambda item: item.node_key)):
        for second in sorted(nodes, key=lambda item: item.node_key)[index + 1 :]:
            if _boxes_overlap(
                _expand(first.target_bounds, source.config.clearance),
                _expand(second.target_bounds, source.config.clearance),
            ):
                _fail(
                    RestorationIssueCode.RESTORE_NODE_COLLISION,
                    f"{first.node_key}|{second.node_key}",
                    "恢复后的真实节点包围盒互相重叠",
                    object_ids=tuple(sorted((*first.object_ids, *second.object_ids))),
                    paths=tuple(sorted((*first.owner_paths, *second.owner_paths))),
                )


def _translated_terminal_anchor(
    terminal: TerminalFragment,
    translations: dict[str, GlobalNodeMutation],
) -> WorldPoint:
    mutation = translations[terminal.node_key]
    return (
        terminal.points[-1][0] + mutation.dx,
        terminal.points[-1][1] + mutation.dy,
    )


def _exterior_points(
    chain: RestorableChain,
    mutation: GlobalRouteMutation,
    translations: dict[str, GlobalNodeMutation],
) -> tuple[WorldPoint, ...]:
    start = _translated_terminal_anchor(chain.start_terminal, translations)
    end = _translated_terminal_anchor(chain.end_terminal, translations)
    start_index = next(
        (index for index, point in enumerate(mutation.expected_points) if _same(point, start)),
        None,
    )
    end_index = next(
        (
            index
            for index in range(len(mutation.expected_points) - 1, -1, -1)
            if _same(mutation.expected_points[index], end)
        ),
        None,
    )
    if start_index is None or end_index is None or start_index >= end_index:
        _fail(
            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
            chain.chain_key,
            "最终线路中找不到按身份绑定的两个边界端点",
            paths=mutation.member_paths,
        )
    return mutation.expected_points[start_index : end_index + 1]


def _routes_equal(
    first: tuple[WorldPoint, ...],
    second: tuple[WorldPoint, ...],
) -> bool:
    return len(first) == len(second) and all(
        _same(left, right) for left, right in zip(first, second)
    )


def _overlap_is_registered(
    first: GlobalRouteMutation,
    second: GlobalRouteMutation,
    first_segment: tuple[WorldPoint, WorldPoint],
    second_segment: tuple[WorldPoint, WorldPoint],
) -> bool:
    overlap = _collinear_overlap(*first_segment, *second_segment)
    first_stubs = first.shared_stubs or (
        (first.shared_prefix,) if first.shared_prefix else ()
    )
    second_stubs = second.shared_stubs or (
        (second.shared_prefix,) if second.shared_prefix else ()
    )
    for first_stub in first_stubs:
        for second_stub in second_stubs:
            same_stub = _routes_equal(first_stub, second_stub) or _routes_equal(
                first_stub,
                tuple(reversed(second_stub)),
            )
            if not same_stub:
                # Staggered exits share only a prefix of their registered stems.
                # Require the same endpoint and coverage of the actual overlap
                # by both registrations, never merely two intersecting stubs.
                if not first_stub or not second_stub or not _same(first_stub[0], second_stub[0]):
                    continue
                for a, b in zip(first_stub, first_stub[1:]):
                    for c, d in zip(second_stub, second_stub[1:]):
                        segments = (first_segment, second_segment, (a, b), (c, d))
                        if any(_collinear_overlap(*first_segment, *segment) <= _EPSILON for segment in segments[1:]):
                            continue
                        axis = 0 if abs(first_segment[0][0] - first_segment[1][0]) > _EPSILON else 1
                        common = min(max(p[axis], q[axis]) for p, q in segments) - max(min(p[axis], q[axis]) for p, q in segments)
                        if common >= overlap - _EPSILON:
                            return True
                continue
            if any(
                _collinear_overlap(*first_segment, start, end)
                >= overlap - _EPSILON
                and _collinear_overlap(*second_segment, start, end)
                >= overlap - _EPSILON
                for start, end in zip(first_stub, first_stub[1:])
            ):
                return True
    return False


def _endpoint_contact_segments(
    points: tuple[WorldPoint, ...],
    box: WorldBox,
    *,
    from_start: bool,
) -> set[int]:
    """Match macro validation's continuous exit/entry, never later reentry."""
    indices = range(len(points) - 1) if from_start else range(len(points) - 2, -1, -1)
    result: set[int] = set()
    for index in indices:
        point = points[index] if from_start else points[index + 1]
        inside = (
            box[0] - _EPSILON <= point[0] <= box[2] + _EPSILON
            and box[1] - _EPSILON <= point[1] <= box[3] + _EPSILON
        )
        if not result or inside:
            result.add(index)
        else:
            break
    return result


def _evaluate_routes(
    source: RestorationInput,
    translations: tuple[GlobalNodeMutation, ...],
    expected: tuple[GlobalRouteMutation, ...],
) -> tuple[tuple[RouteGeometryCheck, ...], tuple[RestorationIssue, ...]]:
    translation_by_key = {item.node_key: item for item in translations}
    chain_by_key = {item.chain_key: item for item in source.chains}
    exterior: dict[str, tuple[WorldPoint, ...]] = {}
    issues: dict[tuple[str, str], RestorationIssue] = {}
    crossing_counts = {item.chain_key: 0 for item in expected}
    for mutation in expected:
        chain = chain_by_key[mutation.chain_key]
        points = _exterior_points(chain, mutation, translation_by_key)
        exterior[mutation.chain_key] = points
        endpoint_contacts: dict[str, set[int]] = {}
        for obstacle in source.obstacles:
            box = _expand(obstacle.bounds, obstacle.clearance)
            contacts: set[int] = set()
            if obstacle.owner_node_key == chain.start_node_key:
                contacts.update(_endpoint_contact_segments(points, box, from_start=True))
            if obstacle.owner_node_key == chain.end_node_key:
                contacts.update(_endpoint_contact_segments(points, box, from_start=False))
            if contacts:
                endpoint_contacts[obstacle.key] = contacts
        for index, (start, end) in enumerate(zip(points, points[1:])):
            if _direction(start, end) is None:
                issues[(mutation.chain_key, "orthogonal")] = RestorationIssue(
                    RestorationIssueCode.RESTORE_GEOMETRY_VIOLATION,
                    mutation.chain_key,
                    "恢复后的站外路线包含斜线或零长度线段",
                    paths=mutation.member_paths,
                )
                continue
            for obstacle in source.obstacles:
                if index in endpoint_contacts.get(obstacle.key, ()):
                    continue
                if _segment_enters_box(
                    start,
                    end,
                    _expand(obstacle.bounds, obstacle.clearance),
                ):
                    issues[(mutation.chain_key, obstacle.key)] = RestorationIssue(
                        RestorationIssueCode.RESTORE_GEOMETRY_VIOLATION,
                        mutation.chain_key,
                        f"恢复路线穿入无关真实障碍 {obstacle.key}",
                        paths=mutation.member_paths,
                    )
    ordered = sorted(expected, key=lambda item: item.chain_key)
    for first_index, first in enumerate(ordered):
        first_points = exterior[first.chain_key]
        for second in ordered[first_index + 1 :]:
            second_points = exterior[second.chain_key]
            for first_segment in zip(first_points, first_points[1:]):
                for second_segment in zip(second_points, second_points[1:]):
                    overlap = _collinear_overlap(*first_segment, *second_segment)
                    if overlap > _EPSILON and not _overlap_is_registered(
                        first,
                        second,
                        first_segment,
                        second_segment,
                    ):
                        for mutation in (first, second):
                            issues[(mutation.chain_key, f"overlap:{first.chain_key}:{second.chain_key}")] = RestorationIssue(
                                RestorationIssueCode.RESTORE_GEOMETRY_VIOLATION,
                                mutation.chain_key,
                                f"线路 {first.chain_key} 与 {second.chain_key} 存在未登记共线重叠",
                                paths=mutation.member_paths,
                            )
                    elif _proper_crossing(*first_segment, *second_segment):
                        crossing_counts[second.chain_key] += 1
    checks = tuple(
        RouteGeometryCheck(
            mutation.chain_key,
            crossing_counts[mutation.chain_key],
            _bends(exterior[mutation.chain_key]),
            _route_length(exterior[mutation.chain_key]),
        )
        for mutation in ordered
    )
    return checks, tuple(
        value for _key, value in sorted(issues.items(), key=lambda item: item[0])
    )


def _candidate_routes(
    start: WorldPoint,
    end: WorldPoint,
    source: RestorationInput,
) -> tuple[tuple[WorldPoint, ...], ...]:
    xs = {start[0], end[0]}
    ys = {start[1], end[1]}
    for obstacle in source.obstacles:
        box = _expand(obstacle.bounds, obstacle.clearance)
        xs.update((box[0] - source.config.track_spacing, box[2] + source.config.track_spacing))
        ys.update((box[1] - source.config.track_spacing, box[3] + source.config.track_spacing))
    values: list[tuple[WorldPoint, ...]] = []
    if _direction(start, end) is not None:
        values.append((start, end))
    values.extend(
        (
            (start, (end[0], start[1]), end),
            (start, (start[0], end[1]), end),
        )
    )
    for x in sorted(xs):
        values.append((start, (x, start[1]), (x, end[1]), end))
    for y in sorted(ys):
        values.append((start, (start[0], y), (end[0], y), end))
    unique: dict[tuple[WorldPoint, ...], tuple[WorldPoint, ...]] = {}
    for value in values:
        normalized = _normalize(value)
        if len(normalized) >= 2 and all(
            _direction(first, second) is not None
            for first, second in zip(normalized, normalized[1:])
        ):
            unique[normalized] = normalized
    return tuple(unique.values())


def _route_with_fixed_shared_prefix(
    route: MacroRoute,
    candidate: tuple[WorldPoint, ...],
) -> tuple[WorldPoint, ...] | None:
    prefix = route.shared_prefix
    if not prefix:
        return candidate
    if len(route.points) >= len(prefix) and _routes_equal(
        route.points[: len(prefix)], prefix
    ):
        if not _same(candidate[0], prefix[-1]):
            return None
        return _normalize(prefix + candidate)
    reversed_prefix = tuple(reversed(prefix))
    if len(route.points) >= len(prefix) and _routes_equal(
        route.points[-len(prefix) :], reversed_prefix
    ):
        if not _same(candidate[-1], prefix[-1]):
            return None
        return _normalize(candidate + reversed_prefix)
    return None


def build_restoration_plan(
    source: RestorationInput,
    cancel_check: CancelCheck,
) -> GlobalRestorationPlan:
    if cancel_check():
        raise GlobalRestorationCancelled()
    translations = _node_translations(source, cancel_check)
    _check_node_collisions(source)
    expected, writes = _build_chain_routes(source, translations, cancel_check)
    checks, issues = _evaluate_routes(source, translations, expected)
    return GlobalRestorationPlan(translations, writes, expected, checks, issues, ())


def _replace_macro_route(
    source: RestorationInput,
    chain_key: str,
    macro_route: MacroRoute,
) -> RestorationInput:
    matching_chains = [
        chain for chain in source.chains if chain.chain_key == chain_key
    ]
    if len(matching_chains) != 1:
        _fail(
            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
            chain_key,
            "局部修复找不到唯一的线路链",
        )
    routes = tuple(
        macro_route if route.chain_key == chain_key else route
        for route in source.session.routing.routes
    )
    if sum(route.chain_key == chain_key for route in source.session.routing.routes) != 1:
        _fail(
            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
            chain_key,
            "局部修复找不到唯一的会话路线",
        )
    routing = replace(
        source.session.routing,
        routes=routes,
        crossings=sum(route.crossings for route in routes),
        bends=sum(route.bends for route in routes),
        total_length=sum(route.length for route in routes),
    )
    session = replace(source.session, routing=routing)
    chains = tuple(
        replace(chain, macro_route=macro_route)
        if chain.chain_key == chain_key
        else chain
        for chain in source.chains
    )
    return replace(source, session=session, chains=chains)


def _repair_candidates(
    route: MacroRoute,
    source: RestorationInput,
) -> tuple[tuple[WorldPoint, ...], ...]:
    prefix = route.shared_prefix
    if not prefix:
        return _candidate_routes(route.points[0], route.points[-1], source)
    if len(route.points) >= len(prefix) and _routes_equal(
        route.points[: len(prefix)], prefix
    ):
        core_candidates = _candidate_routes(prefix[-1], route.points[-1], source)
    elif len(route.points) >= len(prefix) and _routes_equal(
        route.points[-len(prefix) :], tuple(reversed(prefix))
    ):
        core_candidates = _candidate_routes(route.points[0], prefix[-1], source)
    else:
        _fail(
            RestorationIssueCode.RESTORE_LOCAL_ROUTE_FAILED,
            route.chain_key,
            "共享公共出线段不在线路端部，不能在保持它不变的前提下局部修复",
        )
    return tuple(
        combined
        for candidate in core_candidates
        if (combined := _route_with_fixed_shared_prefix(route, candidate)) is not None
    )


def repair_restoration_routes(
    source: RestorationInput,
    initial_plan: GlobalRestorationPlan,
    failed_chain_keys: tuple[str, ...],
    cancel_check: CancelCheck,
) -> GlobalRestorationPlan:
    """Deterministically reroute only failed exterior chains with fixed nodes."""

    requested = tuple(sorted(set(failed_chain_keys)))
    known = {chain.chain_key for chain in source.chains}
    unknown = tuple(key for key in requested if key not in known)
    if unknown:
        _fail(
            RestorationIssueCode.RESTORE_SESSION_INCOMPLETE,
            unknown[0],
            "局部修复请求包含未知线路链",
        )
    if not requested:
        return initial_plan
    working_source = source
    working_plan = initial_plan
    repaired: set[str] = set()
    for chain_key in requested:
        if cancel_check():
            raise GlobalRestorationCancelled()
        chain = next(
            item for item in working_source.chains if item.chain_key == chain_key
        )
        best: tuple[
            tuple[int, float, int, tuple[WorldPoint, ...]],
            RestorationInput,
            GlobalRestorationPlan,
        ] | None = None
        remaining = set(requested) - repaired - {chain_key}
        for points in _repair_candidates(chain.macro_route, working_source):
            if cancel_check():
                raise GlobalRestorationCancelled()
            candidate_route = replace(
                chain.macro_route,
                points=points,
                crossings=0,
                bends=_bends(points),
                length=_route_length(points),
            )
            candidate_source = _replace_macro_route(
                working_source,
                chain_key,
                candidate_route,
            )
            candidate_plan = build_restoration_plan(candidate_source, cancel_check)
            issue_keys = {issue.key for issue in candidate_plan.route_issues}
            if chain_key in issue_keys or any(key not in remaining for key in issue_keys):
                continue
            check = next(
                item
                for item in candidate_plan.route_checks
                if item.chain_key == chain_key
            )
            score = (check.crossings, check.length, check.bends, points)
            if best is None or score < best[0]:
                best = (score, candidate_source, candidate_plan)
        if best is None:
            _fail(
                RestorationIssueCode.RESTORE_LOCAL_ROUTE_FAILED,
                chain_key,
                "在固定节点和固定公共出线段约束下没有找到合法的局部正交路线",
                paths=tuple(member.path for member in chain.members),
            )
        _score, working_source, working_plan = best
        repaired.add(chain_key)
    repaired_expected = tuple(
        replace(route, locally_repaired=True)
        if route.chain_key in repaired
        else route
        for route in working_plan.expected_routes
    )
    return replace(working_plan, expected_routes=repaired_expected)
