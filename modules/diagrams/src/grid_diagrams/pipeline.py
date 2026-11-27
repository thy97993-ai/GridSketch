"""Generate all four complete task views."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping

from grid_model import GridScope

from .adapter import ContextAdapter
from .dataset_index import load_diagram_context, resolve_diagram_input
from .diagrams import (
    DiagramSpec,
    build_single_line_diagram,
    build_station_overview_diagram,
    build_supply_trace_diagram,
    build_supply_trace_display_projection,
    _supply_trace_display_backup_path_indexes,
    build_tie_relation_diagram,
    resolve_target_node,
)
from .layout import deterministic_topological
from .models import Diagnostic, OutputTraceability, TraceMode
from .operating import build_operating_snapshot
from .outputs import write_output_pair
from .render_svg import render_svg
from .relation_color_renderer import render_color_relation_output
from .single_line import prepare_single_line_render
from .station_interconnection_renderer import prepare_station_interconnection_render
from .symbols import (
    symbol_library_metadata,
    unsupported_symbol_diagnostics,
)
from .tie_catalog import load_feeder_tie_catalog
from .topology import build_incidence_topology
from .trace import DEFAULT_TRACE_PATHS, trace_source_paths


OUTPUT_KINDS = (
    "single_line",
    "tie_relation",
    "station_total",
    "supply_trace",
)


@dataclass(frozen=True)
class GeneratedArtifact:
    kind: str
    svg_path: Path
    json_path: Path
    node_count: int
    edge_count: int
    diagnostic_count: int


@dataclass(frozen=True)
class PipelineResult:
    dataset_fingerprint: str
    feeder_id: str
    station_id: str
    target_node_key: str
    artifacts: tuple[GeneratedArtifact, ...]
    confirmed_tie_switch_count: int
    confirmed_tie_pair_count: int


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _validate_output_boundary(
    output_dir: Path,
    *,
    protected_inputs: Iterable[Path | None],
) -> None:
    resolved_output = output_dir.resolve()
    for candidate in protected_inputs:
        if candidate is None:
            continue
        protected = candidate.resolve()
        if _is_within(resolved_output, protected):
            raise ValueError(
                "output directory must not be inside a dataset, SVG, or "
                f"ProjectContext input root: {protected}"
            )


def _diagnostic_key(item: Diagnostic) -> tuple[str, ...]:
    return (
        item.code,
        item.severity.value,
        item.subject,
        item.message,
        "|".join(item.source_row_ids),
        item.raw_target_id or "",
        "|".join(key.stable_id for key in item.candidate_node_keys),
    )


def _augment_spec(
    spec: DiagramSpec,
    *,
    extra_metadata: Mapping[str, object],
    diagnostics: Iterable[Diagnostic] = (),
) -> DiagramSpec:
    combined = {
        _diagnostic_key(item): item
        for item in (
            *spec.diagnostics,
            *diagnostics,
            *unsupported_symbol_diagnostics(spec.nodes),
        )
    }
    metadata = dict(spec.metadata)
    metadata.update(extra_metadata)
    return replace(
        spec,
        diagnostics=tuple(combined[key] for key in sorted(combined)),
        metadata=metadata,
    )


def _feeder_labels(adapter: ContextAdapter) -> Mapping[str, object]:
    return {
        item.raw_id: item
        for item in adapter.context.catalog.feeders.list(
            scope=GridScope.DISTRIBUTION
        )
    }


def _feeder_station(adapter: ContextAdapter) -> Mapping[str, str]:
    result: dict[str, str] = {}
    for item in adapter.context.catalog.feeders.list(
        scope=GridScope.DISTRIBUTION
    ):
        station_id = item.get("START_ST_ID")
        if station_id:
            result[item.raw_id] = str(station_id)
    return result


def _station_labels(adapter: ContextAdapter) -> Mapping[str, object]:
    return {
        item.raw_id: item
        for item in adapter.context.catalog.substations.list(
            scope=GridScope.TRANSMISSION
        )
    }


def _relevant_graph_diagnostics(
    diagnostics: Iterable[Diagnostic],
    spec: DiagramSpec,
) -> tuple[Diagnostic, ...]:
    """Keep local evidence without copying every dataset orphan into every file."""

    node_keys = {node.node_id for node in spec.nodes}
    raw_ids = {node.raw_id for node in spec.nodes}
    relevant: list[Diagnostic] = []
    for item in diagnostics:
        if (
            item.raw_target_id in raw_ids
            or item.subject in node_keys
            or item.subject in raw_ids
            or any(key.stable_id in node_keys for key in item.candidate_node_keys)
        ):
            relevant.append(item)
    return tuple(relevant)


def _preflight_outputs(output_dir: Path, *, force: bool) -> None:
    existing = tuple(
        output_dir / f"{kind}.{suffix}"
        for kind in OUTPUT_KINDS
        for suffix in ("svg", "json")
        if (output_dir / f"{kind}.{suffix}").exists()
    )
    if existing and not force:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"refusing to overwrite existing outputs ({names}); pass --force explicitly"
        )


def generate_all_diagrams(
    *,
    output_dir: str | Path,
    feeder_selector: str,
    target_selector: str,
    station_selector: str = "SUB004",
    context_artifact: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    feeder_tie_catalog: str | Path | None = None,
    trace_mode: TraceMode | str = TraceMode.DEFINITE,
    max_paths: int = DEFAULT_TRACE_PATHS,
    force: bool = False,
) -> PipelineResult:
    """Emit the four complete diagram and metadata pairs."""

    if not str(feeder_selector).strip():
        raise ValueError("feeder selector must not be empty")
    if not str(target_selector).strip():
        raise ValueError("target selector must not be empty")
    if max_paths < 1:
        raise ValueError("max_paths must be at least 1")

    destination = _resolved(output_dir)
    resolved_input = resolve_diagram_input(
        context_artifact=context_artifact,
        dataset_dir=dataset_dir,
        feeder_tie_catalog=feeder_tie_catalog,
    )
    artifact_path = resolved_input.context_artifact
    dataset_path = resolved_input.dataset_dir
    catalog_path = resolved_input.feeder_tie_catalog
    _validate_output_boundary(
        destination,
        protected_inputs=(artifact_path, dataset_path, catalog_path),
    )
    _preflight_outputs(destination, force=force)
    tie_catalog = load_feeder_tie_catalog(
        catalog_path,
        expected_run_id=(resolved_input.active_index.run_id if resolved_input.active_index else None),
        expected_snapshot_id=(resolved_input.active_index.snapshot_id if resolved_input.active_index else None),
    )

    context = load_diagram_context(resolved_input)
    adapter = ContextAdapter.from_context(context)
    traceability = OutputTraceability(
        preprocessing_version=adapter.preprocessing_version
    )
    feeder = adapter.resolve_feeder(feeder_selector)
    station = adapter.resolve_station(station_selector)

    graph_result = build_incidence_topology(adapter)
    topology = graph_result.topology
    snapshot = build_operating_snapshot(adapter, topology)
    target = resolve_target_node(topology, target_selector)
    feeder_station = _feeder_station(adapter)
    trace_result = trace_source_paths(
        topology,
        snapshot,
        target.key,
        mode=TraceMode(trace_mode),
        max_paths=max_paths,
        feeder_station=feeder_station,
    )
    labels = _feeder_labels(adapter)
    station_labels = _station_labels(adapter)
    single_line = build_single_line_diagram(topology, snapshot, feeder)
    room_labels = {
        room.raw_id: room.name
        for room in adapter.context.catalog.rooms.list()
        if room.name
    }
    single_line = replace(
        single_line,
        metadata={**single_line.metadata, "room_labels": room_labels},
    )
    tie_relation = build_tie_relation_diagram(
        tie_catalog,
        focus_feeder_id=feeder.raw_id,
    )
    station_total = build_station_overview_diagram(
        tie_catalog,
        station_selector=station_selector,
    )
    supply_trace = build_supply_trace_diagram(
        topology,
        snapshot,
        trace_result,
        complete=True,
    )

    common_metadata = {
        "input_dataset": resolved_input.metadata(),
        "input_graph_diagnostic_count": len(graph_result.diagnostics),
        "input_operating_diagnostic_count": len(snapshot.diagnostics),
        "confirmed_tie_switch_count": tie_catalog.confirmed_switch_count,
        "confirmed_tie_pair_count": tie_catalog.confirmed_feeder_pair_count,
        "functional_tie_switch_count": tie_catalog.functional_switch_count,
        "functional_tie_pair_count": tie_catalog.functional_feeder_pair_count,
        "functional_tie_state_class_counts": (
            tie_catalog.functional_state_class_counts
        ),
            "symbol_source_policy": "offline standard-SVG symbol library; runtime dataset scanning disabled",
    }
    specs = (
        _augment_spec(
            single_line,
            extra_metadata=common_metadata,
            diagnostics=_relevant_graph_diagnostics(
                graph_result.diagnostics, single_line
            ),
        ),
        _augment_spec(
            tie_relation,
            extra_metadata=common_metadata,
        ),
        _augment_spec(
            station_total,
            extra_metadata=common_metadata,
        ),
        _augment_spec(
            supply_trace,
            extra_metadata=common_metadata,
            diagnostics=_relevant_graph_diagnostics(
                graph_result.diagnostics, supply_trace
            ),
        ),
    )

    # Compute every payload before touching the destination.  Selector or
    # rendering errors therefore cannot leave a misleading partial run.
    prepared: list[tuple[DiagramSpec, object, str]] = []
    for spec in specs:
        if spec.kind == "single_line":
            single_line_prepared = prepare_single_line_render(
                spec,
                room_labels=room_labels,
            )
            prepared.append(
                (
                    single_line_prepared.spec,
                    single_line_prepared.layout,
                    single_line_prepared.svg_text,
                )
            )
            continue
        if spec.kind == "tie_relation":
            svg_text, layout = render_color_relation_output(spec)
            prepared.append((spec, layout, svg_text))
            continue
        if spec.kind == "station_total":
            station_prepared = prepare_station_interconnection_render(spec)
            prepared.append(
                (
                    station_prepared.spec,
                    station_prepared.layout,
                    station_prepared.svg_text,
                )
            )
            continue
        layout_edges = (
            (edge.source, edge.target)
            for edge in spec.edges
        )
        layout = deterministic_topological(
            (node.node_id for node in spec.nodes),
            layout_edges,
            roots=spec.roots,
        )
        if spec.kind == "supply_trace":
            display_backup_policy = "one_representative_per_source_bus"
            display_nodes, display_edges = build_supply_trace_display_projection(
                spec,
                backup_display_policy=display_backup_policy,
            )
            display_node_ids = {node.node_id for node in display_nodes}
            display_layout = deterministic_topological(
                display_node_ids,
                (
                    (edge.source, edge.target)
                    for edge in display_edges
                    if edge.source in display_node_ids
                    and edge.target in display_node_ids
                ),
                roots=tuple(root for root in spec.roots if root in display_node_ids),
                x_gap=120.0,
                y_gap=64.0,
                max_columns_per_band=30,
                max_pack_width=3600.0,
            )
            spec = replace(
                spec,
                metadata={
                    **spec.metadata,
                    "display_projection_policy": (
                        "single_line_projection_route_only_"
                        f"{display_backup_policy}"
                    ),
                    "display_backup_path_policy": display_backup_policy,
                    "display_backup_path_count": len(
                        _supply_trace_display_backup_path_indexes(
                            spec,
                            backup_display_policy=display_backup_policy,
                        )
                    ),
                    "display_backup_path_indexes": tuple(
                        sorted(
                            _supply_trace_display_backup_path_indexes(
                                spec,
                                backup_display_policy=display_backup_policy,
                            )
                        )
                    ),
                    "display_node_count": len(display_nodes),
                    "display_edge_count": len(display_edges),
                    "display_hidden_terminal_count": sum(
                        node.kind == "terminal" for node in spec.nodes
                    ),
                    "display_hidden_feeder_segment_count": sum(
                        node.symbol_key == "1702"
                        and node.node_id not in display_node_ids
                        for node in spec.nodes
                    ),
                },
            )
            prepared.append(
                (
                    spec,
                    layout,
                    render_svg(
                        spec,
                        layout,
                        symbol_index=symbol_index,
                        display_nodes=display_nodes,
                        display_edges=display_edges,
                        display_layout=display_layout,
                    ),
                )
            )
            continue
        prepared.append(
            (
                spec,
                layout,
                render_svg(
                    spec,
                    layout,
                ),
            )
        )

    artifacts: list[GeneratedArtifact] = []
    for spec, layout, svg_text in prepared:
        written_svg, written_json = write_output_pair(
            spec,
            layout,
            svg_text,
            destination,
            symbol_metadata=symbol_library_metadata(),
            traceability=traceability,
        )
        artifacts.append(
            GeneratedArtifact(
                kind=spec.kind,
                svg_path=written_svg,
                json_path=written_json,
                node_count=len(spec.nodes),
                edge_count=len(spec.edges),
                diagnostic_count=len(spec.diagnostics),
            )
        )

    return PipelineResult(
        dataset_fingerprint=topology.dataset_fingerprint,
        feeder_id=feeder.raw_id,
        station_id=station.raw_id,
        target_node_key=target.key.stable_id,
        artifacts=tuple(artifacts),
        confirmed_tie_switch_count=tie_catalog.confirmed_switch_count,
        confirmed_tie_pair_count=tie_catalog.confirmed_feeder_pair_count,
    )


__all__ = [
    "GeneratedArtifact",
    "OUTPUT_KINDS",
    "PipelineResult",
    "generate_all_diagrams",
]
