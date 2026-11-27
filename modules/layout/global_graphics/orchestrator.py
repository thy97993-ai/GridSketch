from __future__ import annotations

from dataclasses import replace
import math

from .graph import build_layout_forest, build_layout_graph, prune_layout_graph
from .layout import generate_abstract_candidates
from .model import (
    CancelCheck,
    GlobalGraphicsInput,
    MacroIssue,
    MacroIssueCode,
    MacroLayoutCancelled,
    MacroLayoutFailure,
    MacroLayoutMode,
    MacroLayoutMetrics,
    MacroLayoutSession,
    ProgressCallback,
)
from .ordering import optimize_feeder_orders
from .physicalize import physicalize_candidate
from .preview import render_macro_preview
from .routing import route_macro_layout
from .routing import finalize_macro_routes
from .refinement import proxy_rank, refine_macro_layout
from .snapshot import build_macro_snapshot


def _raise_if_cancelled(cancel_check: CancelCheck) -> None:
    if cancel_check():
        raise MacroLayoutCancelled()


def _aspect_penalty(physical, config):
    left, top, right, bottom = physical.canvas_bounds
    aspect = max(right - left, 1e-9) / max(bottom - top, 1e-9)
    # A tolerance band leaves room to improve routing within a balanced shape.
    return max(0.0, abs(math.log(aspect / config.target_canvas_aspect)) - math.log(1.25))


def _candidate_score(abstract, physical, routing, config):
    min_x, min_y, max_x, max_y = physical.canvas_bounds
    width = max_x - min_x
    height = max_y - min_y
    area = width * height
    aspect = max(width / max(height, 1e-9), height / max(width, 1e-9))
    return (
        _aspect_penalty(physical, config),
        routing.crossings,
        routing.total_length,
        routing.bends,
        area,
        aspect,
        abstract.key,
    )


def _physical_candidates_by_proxy(
    graph,
    forest,
    abstract_candidates,
    config,
):
    """Physicalize the bounded candidate set and rank it for real routing.

    The proxy is deliberately advisory: every selected candidate still runs
    through the complete router and public hard validator.
    """

    ranked = []
    failures: list[MacroIssue] = []
    for abstract in abstract_candidates:
        try:
            physical = physicalize_candidate(graph, abstract, config)
        except MacroLayoutFailure as error:
            failures.append(error.issue)
            continue
        ranked.append(
            (
                (_aspect_penalty(physical, config), *proxy_rank(graph, forest, abstract, physical, config)),
                abstract,
                physical,
            )
        )
    ordered = tuple(sorted(ranked, key=lambda item: item[0]))
    return ordered[: config.physical_candidate_limit], tuple(failures)


def _assemble_session(
    source,
    snapshot,
    graph,
    forest,
    orders,
    abstract,
    physical,
    routing,
    pruning,
    refinement=None,
):
    metrics = MacroLayoutMetrics(
        station_count=len(graph.station_nodes),
        atomic_node_count=len(graph.atomic_nodes),
        component_count=len(forest.components),
        port_count=sum(
            len(item.ports) for item in graph.station_nodes + graph.atomic_nodes
        ),
        feeder_count=sum(len(item.feeders) for item in forest.components),
        tree_edge_count=sum(len(item.tree_edge_keys) for item in forest.components),
        chord_edge_count=sum(len(item.chord_edge_keys) for item in forest.components),
        route_count=len(routing.routes),
        crossings=routing.crossings,
        bends=routing.bends,
        total_length=routing.total_length,
    )
    ledger = tuple(
        sorted(
            (
                *((item.key, item.member_paths) for item in graph.station_nodes),
                *((item.key, item.member_paths) for item in graph.atomic_nodes),
            ),
            key=lambda item: item[0],
        )
    )
    return MacroLayoutSession(
        graph,
        forest,
        orders,
        abstract,
        physical,
        routing,
        metrics,
        ledger,
        preview_svg="",
        refinement=refinement,
        pruning=pruning,
    )


def build_macro_layout_session(
    source: GlobalGraphicsInput,
    *,
    cancel_check: CancelCheck,
    progress: ProgressCallback,
    preferred_hub_key: str | None = None,
    preferred_layout_mode: MacroLayoutMode | None = None,
) -> MacroLayoutSession:
    progress("宏节点与端口预检", 5)
    _raise_if_cancelled(cancel_check)
    snapshot = build_macro_snapshot(source)
    graph, pruning = prune_layout_graph(build_layout_graph(snapshot))
    if not graph.components:
        raise MacroLayoutFailure(
            MacroIssue(
                MacroIssueCode.ABSTRACT_LAYOUT_EXHAUSTED,
                "all-components",
                "没有可供布局的宏节点",
            )
        )
    forest = build_layout_forest(graph, preferred_hub_key=preferred_hub_key)
    progress("结构图与布局馈线", 20)
    _raise_if_cancelled(cancel_check)
    orders = optimize_feeder_orders(graph, forest, source.config, cancel_check)
    progress("馈线顺序优化", 35)
    _raise_if_cancelled(cancel_check)
    abstract_candidates = generate_abstract_candidates(
        graph, forest, orders, source.config
    )
    if preferred_layout_mode is not None:
        abstract_candidates = tuple(
            item for item in abstract_candidates if item.mode == preferred_layout_mode
        )
    progress("递归抽象布局", 50)
    progress("真实尺寸宏节点展开", 65)
    ranked_physical, physical_failures = _physical_candidates_by_proxy(
        graph,
        forest,
        abstract_candidates,
        source.config,
    )
    successful = []
    failures: list[MacroIssue] = list(physical_failures)
    routing_progress_emitted = False
    for _proxy, abstract, physical in ranked_physical:
        _raise_if_cancelled(cancel_check)
        if successful and _aspect_penalty(physical, source.config) > min(item[0][0] for item in successful):
            # The leading score cannot improve, so routing this fallback is unnecessary.
            continue
        try:
            if not routing_progress_emitted:
                progress("宏节点正交布线", 80)
                routing_progress_emitted = True
            routing = route_macro_layout(
                graph, forest, physical, source.config, cancel_check
            )
            if routing.issues:
                raise MacroLayoutFailure(routing.issues[0])
            routing = finalize_macro_routes(graph, physical, routing.routes, source.config)
            if routing.issues:
                raise MacroLayoutFailure(routing.issues[0])
            successful.append(
                (
                    _candidate_score(abstract, physical, routing, source.config),
                    abstract,
                    physical,
                    routing,
                )
            )
            if source.config.first_feasible_candidate:
                break
        except MacroLayoutFailure as error:
            failures.append(error.issue)
    if not successful:
        if failures:
            raise MacroLayoutFailure(
                min(failures, key=lambda item: (item.code.value, item.key))
            )
        raise MacroLayoutFailure(
            MacroIssue(
                MacroIssueCode.ABSTRACT_LAYOUT_EXHAUSTED,
                "all-components",
                "没有生成可供尺寸展开的完整抽象布局候选",
            )
        )
    progress("候选评分", 92)
    _score, abstract, physical, routing = min(
        successful, key=lambda item: item[0]
    )
    progress("宏节点位置精修", 86)
    # Existing feeder moves assume straight trunks and can dismantle radial sectors.
    refinement = refine_macro_layout(
        graph,
        forest,
        orders,
        abstract,
        physical,
        routing,
        replace(source.config, refinement_enabled=False) if abstract.mode is MacroLayoutMode.BALANCED else source.config,
        cancel_check,
        progress,
    )
    abstract, physical, routing = (
        refinement.abstract,
        refinement.physical,
        refinement.routing,
    )
    progress("候选评分", 95)
    session = _assemble_session(
        source,
        snapshot,
        graph,
        forest,
        orders,
        abstract,
        physical,
        routing,
        pruning,
        refinement,
    )
    preview = render_macro_preview(session)
    progress("宏节点预览完成", 100)
    return replace(session, preview_svg=preview)
