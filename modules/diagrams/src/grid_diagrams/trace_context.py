"""Model input for tracing, independent of SVG handoffs and feeder drawing."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .models import IncidenceTopology, OperatingSnapshot


@dataclass(frozen=True)
class TraceContext:
    topology: IncidenceTopology
    snapshot: OperatingSnapshot
    feeder_station: Mapping[str, str]
    room_labels: Mapping[str, str]
    graph_diagnostic_count: int = 0
    operating_diagnostic_count: int = 0
    station_topology: IncidenceTopology | None = None


def build_trace_context(project_context: object) -> TraceContext:
    """Build physical topology and state once from the selected model version."""
    from grid_model import EntityKind, GridScope

    from .adapter import ContextAdapter
    from .operating import build_operating_snapshot
    from .topology import build_incidence_topology

    adapter = ContextAdapter.from_context(project_context)
    graph = build_incidence_topology(adapter)
    snapshot = build_operating_snapshot(adapter, graph.topology)
    return TraceContext(
        topology=graph.topology,
        snapshot=snapshot,
        feeder_station=MappingProxyType({
            item.raw_id: str(item.get("START_ST_ID"))
            for item in adapter.context.catalog.feeders.list(scope=GridScope.DISTRIBUTION)
            if item.get("START_ST_ID")
        }),
        room_labels=MappingProxyType({
            room.raw_id: room.name
            for room in adapter.context.catalog.directory(EntityKind.ROOM).list()
            if room.name
        }),
        graph_diagnostic_count=len(graph.diagnostics),
        operating_diagnostic_count=len(snapshot.diagnostics),
    )


def build_station_context(
    project_context: object, trace_context: TraceContext, feeder_id: str | None,
) -> IncidenceTopology | None:
    """Select the same station context as the semantic feeder view, without drawing it.

    This affects annotations only. The trace always searches trace_context.topology.
    Without a resolvable feeder, retain path-owned stations rather than guessing
    a feeder or scanning every station in the network for supplementary labels.
    """
    from .adapter import ContextAdapter
    from .diagrams import build_single_line_diagram
    from .feeder_context import scope_feeder_context

    if not feeder_id:
        return None
    adapter = ContextAdapter.from_context(project_context)
    try:
        feeder = adapter.resolve_feeder(feeder_id)
    except LookupError:
        return None
    # This pure model projection builds device/terminal membership, no glyphs,
    # coordinates, routes, quality audit, serialization or intermediate files.
    view = build_single_line_diagram(trace_context.topology, trace_context.snapshot, feeder)
    return scope_feeder_context(trace_context.topology, view, trace_context.snapshot)


__all__ = ["TraceContext", "build_trace_context", "build_station_context"]
