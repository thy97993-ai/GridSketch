"""Bounded route feedback followed by evaluation of actual switch geometry.

Weights rank valid drawings; they never change relationship/state semantics.
The unmodified step-4 result is always retained as the comparison candidate.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import log

from .layout import Point
from .station_skeleton import _cross
from .station_region_options import (RegionLayoutOptions, RegionPlacementOptions,
                                     RegionRoutingOptions, option, option_schema, _validate)
from .station_region_placement import place_station_regions
from .station_region_routing import route_station_regions


@dataclass(frozen=True)
class RegionOptimizationOptions:
    route_candidate_budget: int = option(18, "实际布线候选预算（含基线）", "integer", 1)
    expansion_candidate_budget: int = option(3, "实际开关展开候选预算（含基线）", "integer", 1)
    crossing_weight: float = option(4.0, "交叉相对基线权重", "number", 0)
    area_weight: float = option(1.0, "面积相对基线权重", "number", 0)
    length_weight: float = option(1.0, "线长相对基线权重", "number", 0)
    bend_weight: float = option(0.5, "折弯相对基线权重", "number", 0)
    aspect_weight: float = option(0.5, "宽高比偏好权重", "number", 0)
    preferred_aspect_ratio: float | None = option(None, "目标宽高比", "number", 0.1)

    def __post_init__(self):
        _validate(self)
        if not any(getattr(self, k + "_weight") for k in ("crossing", "area", "length", "bend", "aspect")):
            raise ValueError("at least one optimization weight must be positive")


def route_metrics(geometry):
    """Estimate shared trunk geometry; actual banks are measured after expansion."""
    segments = []
    crossings = length = bends = 0
    for route in geometry["routes"]:
        points = [Point(*p) for p in route["points"]]
        bends += max(0, len(points) - 2)
        for a, b in zip(points, points[1:]):
            length += abs(a.x-b.x)+abs(a.y-b.y)
            for eid, c, d in segments:
                if eid != route["edge_id"] and _cross(a, b, c, d):
                    crossings += 1
            segments.append((route["edge_id"], a, b))
    box = geometry["bounds"]
    return dict(crossings=crossings, length=length, bends=bends,
                area=box["width"]*box["height"], aspect=box["width"]/box["height"])


def drawing_score(metrics, baseline, options):
    value = sum(getattr(options, name + "_weight") * metrics[key] / max(1, baseline[key])
                for name, key in (("crossing", "crossings"), ("area", "area"),
                                  ("length", "length"), ("bend", "bends")))
    target = options.preferred_aspect_ratio
    aspect = abs(log(metrics["aspect"] / target)) if target else max(0, abs(log(metrics["aspect"]))-log(2))
    return value + options.aspect_weight*aspect


def _placement_key(geometry):
    def box_key(box):
        return tuple(round(box[k], 7) for k in ("x", "y", "width", "height"))
    return tuple((r["station_id"], box_key(r["bounds"]),
                  tuple((fid, box_key(b)) for fid, b in sorted(r["nodes"].items())))
                 for r in sorted(geometry["regions"], key=lambda r: r["station_id"]))


def optimize_region_routes(analysis, *, layout_options=None, placement_options=None,
                           routing_options=None, options=None, baseline=None, progress=None):
    """Try direction and local orientation hypotheses using real routed cost."""
    options = options or RegionOptimizationOptions()
    layout_options = layout_options or RegionLayoutOptions()
    placement_options = placement_options or RegionPlacementOptions()
    routing_options = routing_options or RegionRoutingOptions()
    if baseline is None:
        baseline = route_station_regions(place_station_regions(analysis, layout_options=layout_options,
                                          options=placement_options), options=routing_options)
    if not baseline.get("step4_passed"):
        raise ValueError("optimization requires a verified step-4 baseline")
    base_metrics = route_metrics(baseline)
    candidates = [("baseline", baseline, base_metrics)]
    records = []
    seen = {_placement_key(baseline)}
    attempted = 1
    directions = analysis["direction_search"]["candidates"]
    orientations = (("auto", "horizontal", "vertical") if layout_options.component_orientation == "auto"
                    else (layout_options.component_orientation,))
    # Interleave directions and orientation so low budgets do not consume all
    # work on mirror-equivalent direction candidates with identical internals.
    for i in range(max(len(directions), 3)):
        if attempted >= options.route_candidate_budget:
            break
        for offset, orientation in enumerate(orientations):
            if attempted >= options.route_candidate_budget:
                break
            subset = deepcopy(analysis)
            subset["direction_search"]["candidates"] = [directions[(i+offset) % len(directions)]]
            local = replace(layout_options, component_orientation=orientation)
            geometry = place_station_regions(subset, layout_options=local, options=placement_options)
            identity = _placement_key(geometry)
            if identity in seen:
                continue
            seen.add(identity)
            name = f"direction-{(i+offset) % len(directions)}-{orientation}"
            attempted += 1
            if progress:
                progress({"phase": "route_candidate", "candidate": name, "attempt": attempted})
            try:
                routed = route_station_regions(geometry, options=routing_options)
            except ValueError as exc:
                records.append(dict(candidate=name, status="routing_failed", error=str(exc)))
                continue
            candidates.append((name, routed, route_metrics(routed)))
    for name, geometry, metrics in candidates:
        records.append(dict(candidate=name, status="routed", metrics=metrics,
                            score=drawing_score(metrics, base_metrics, options)))
    ranked = sorted(candidates, key=lambda c: (drawing_score(c[2], base_metrics, options), c[0] != "baseline", c[0]))
    return ranked, {"options": asdict(options), "option_schema": option_schema(RegionOptimizationOptions),
                    "attempted_count": attempted, "candidates": records,
                    "selected_pair_candidate": ranked[0][0],
                    "score_semantics": "shared_trunk_pair_route_proxy",
                    "baseline_metrics": base_metrics, "selected_pair_metrics": ranked[0][2]}


def optimize_expanded_candidates(source, ranked, report, *, expand, metrics, options=None,
                                 progress=None):
    """Choose with actual expanded routes, never compare pair counts to device counts.

    The callbacks keep this optimizer independent of the preview symbol renderer.
    Expansion failures remain visible; they cannot silently pass acceptance.
    """
    options = options or RegionOptimizationOptions()
    baseline = next(c for c in ranked if c[0] == "baseline")
    selected = [baseline] + [c for c in ranked if c[0] != "baseline"][:options.expansion_candidate_budget-1]
    valid, records = [], []
    for name, routed, _ in selected:
        if progress:
            progress({"phase": "switch_expansion", "candidate": name})
        try:
            expanded = expand(source, routed)
            if not expanded.get("step5_passed"):
                raise ValueError("expanded candidate did not pass step-5 geometry checks")
            measured = metrics(expanded)
        except ValueError as exc:
            records.append(dict(candidate=name, status="expansion_failed", error=str(exc),
                                checks=getattr(exc, "checks", None)))
            continue
        valid.append((name, expanded, measured))
    if not valid:
        raise ValueError(f"no valid switch-expanded candidate: {records}")
    reference = next((c for c in valid if c[0] == "baseline"), valid[0])
    for name, expanded, measured in valid:
        records.append(dict(candidate=name, status="expanded", metrics=measured,
                            score=drawing_score(measured, reference[2], options)))
    best = min(valid, key=lambda c: (drawing_score(c[2], reference[2], options), c[0] != "baseline", c[0]))
    result = deepcopy(best[1])
    result["stage"] = "optimized_switches"
    result["pending"] = [p for p in result.get("pending", []) if p != "route_feedback_optimization"]
    result["optimization"] = {**report, "expansion_candidates": records, "selected_candidate": best[0],
        "comparison_reference": reference[0], "baseline_expansion_available": reference[0] == "baseline",
        "expanded_before": reference[2], "expanded_after": best[2],
        "score_semantics": "actual_switch_expanded_geometry_relative_to_reference",
        "search_scope": "bounded_direction_and_orientation_search_not_global_optimum"}
    return result
