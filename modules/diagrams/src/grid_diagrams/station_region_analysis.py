"""Data-driven region analysis for station-total diagrams, without drawing.

Membership is containment, not electrical connectivity. Direction scores are
engineering preferences. Boundary planarity is only a necessary coarse test:
it says nothing about dimensions, terminal placement or outside corridors.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations, permutations
from math import ceil, log2

import networkx as nx

from .diagrams import DiagramSpec
from .station_skeleton import FUNCTIONAL_TIE_EDGE_KINDS, PAIR_KIND, build_station_skeleton
from .station_region_options import DIRECTION_METRICS, RegionAnalysisOptions, option_schema


def _component_sets(graph):
    return sorted((tuple(sorted(c)) for c in nx.connected_components(graph)),
                  key=lambda c: (-len(c), c))


def _shape(graph):
    if len(graph) == 1:
        return "isolated"
    rank = graph.number_of_edges() - len(graph) + 1
    if rank > 1:
        return "multi_cycle"
    if rank == 1:
        return "single_cycle"
    return "branch" if max(dict(graph.degree()).values()) >= 3 else "chain"


def _read_projection(source):
    spec = build_station_skeleton(source)
    nodes = {n.node_id: n for n in spec.nodes}
    if len(nodes) != len(spec.nodes) or len({e.edge_id for e in spec.edges}) != len(spec.edges):
        raise ValueError("duplicate display node or edge identity")
    stations = {}
    for n in spec.nodes:
        if n.kind != "station":
            continue
        sid = n.station_id or n.raw_id
        if sid in stations:
            raise ValueError(f"duplicate station identity: {sid}")
        stations[sid] = n
    focus = source.metadata.get("focus_station_id")
    if focus not in stations:
        raise ValueError(f"explicit focus station is absent: {focus}")
    feeders = {k: n for k, n in nodes.items() if n.kind == "feeder"}
    for k, n in feeders.items():
        if n.station_id not in stations:
            raise ValueError(f"feeder has no displayed owner station: {k}")
    memberships = {}
    for e in spec.edges:
        if e.kind != "administrative_membership":
            continue
        if e.target not in feeders or e.source not in nodes:
            raise ValueError(f"invalid station membership: {e.edge_id}")
        owner = stations[feeders[e.target].station_id]
        if e.source != owner.node_id or e.physical or e.target in memberships:
            raise ValueError(f"conflicting station membership: {e.edge_id}")
        memberships[e.target] = e.edge_id
    if set(memberships) != set(feeders):
        raise ValueError("every feeder needs its explicit station membership")
    if set(memberships.values()) != {e.edge_id for e in source.edges if e.kind == "administrative_membership"}:
        raise ValueError("source station membership was omitted by projection")
    pair_edges = [e for e in spec.edges if e.kind == PAIR_KIND]
    for field, expected in (
        ("source_switch_node_ids", {n.node_id for n in source.nodes if n.kind == "tie_switch"}),
        ("source_edge_ids", {e.edge_id for e in source.edges if e.kind in FUNCTIONAL_TIE_EDGE_KINDS}),
    ):
        actual = [key for e in pair_edges for key in e.attributes[field]]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError(f"pair projection did not preserve exact {field}")
    return spec, stations, feeders, memberships, str(focus)


def _direction_candidates(external_ids, couplings, station_links, loads, options):
    sides = ("N", "E", "S", "W")
    external_ids = tuple(sorted(external_ids))
    def score(placement):
        opposite_feeders = opposite_components = link_distance = 0
        for row in couplings:
            a, b = row["station_ids"]
            if a not in placement or b not in placement:
                continue
            distance = abs(sides.index(placement[a]) - sides.index(placement[b]))
            if distance == 2:
                opposite_feeders += len(row["shared_feeder_node_ids"])
                opposite_components += len(row["shared_component_ids"])
        for row in station_links:
            a, b = row["station_ids"]
            if a in placement and b in placement:
                distance = abs(sides.index(placement[a]) - sides.index(placement[b]))
                link_distance += min(distance, 4-distance) * row["pair_count"]
        counts = [sum(v == side for v in placement.values()) for side in sides]
        side_loads = [sum(loads[k] for k, v in placement.items() if v == side) for side in sides]
        metrics = dict(zip(DIRECTION_METRICS, (max(counts, default=0), opposite_feeders,
                           opposite_components, link_distance, max(side_loads, default=0))))
        return tuple(metrics[k] for k in options.direction_score_order)
    def key(placement):
        return score(placement), tuple(sorted(placement.items()))
    capacity = options.regions_per_side or max(1, ceil(len(external_ids)/4))
    if capacity * 4 < len(external_ids):
        raise ValueError("regions_per_side cannot accommodate all external stations")
    if len(external_ids) <= 4 and capacity == 1:
        candidates = [dict(zip(external_ids, arrangement))
                      for arrangement in permutations(sides, len(external_ids))]
        mode = "enumerated_distinct_primary_sides"
        considered = len(candidates)
    else:
        # More than four neighbours share sides; none is dropped or duplicated.
        candidates = [{}]
        considered = 0
        order = sorted(external_ids, key=lambda sid: (-loads[sid], sid))
        for sid in order:
            expanded = []
            for placement in candidates:
                for side in sides:
                    if sum(v == side for v in placement.values()) < capacity:
                        expanded.append({**placement, sid: side})
            considered += len(expanded)
            candidates = sorted(expanded, key=key)[:options.direction_beam_width]
        mode = "bounded_shared_side_beam"
    rows = []
    for placement in sorted(candidates, key=key)[:options.direction_candidate_limit]:
        rows.append({"primary_sides": dict(sorted(placement.items())),
                     "side_order_candidates": {side: sorted(k for k, v in placement.items() if v == side) for side in sides},
                     "proxy_score": score(placement), "geometric_layout_verified": False})
    return {"mode": mode, "considered_states": considered,
            "score_order": options.direction_score_order,
            "effective_regions_per_side": capacity,
            "score_semantics": "soft_preference_not_crossing_count",
            "within_side_order_semantics": "deterministic_seed_requires_routing_refinement",
            "candidates": rows}


def _canonical_windows(windows):
    return tuple(sorted((sid, tuple(sorted(pair_ids))) for sid, pair_ids in windows if pair_ids))


def _window_result(windows, contacts):
    """Contract each connected inner component and add a common exterior vertex.

    An embedding places all window vertices on one face. It does NOT place the
    original feeders, prove outside-region routability or impose primary sides.
    """
    graph = nx.Graph()
    exterior = ("outside",)
    graph.add_node(exterior)
    records = []
    targets = defaultdict(set)
    for i, (sid, pair_ids) in enumerate(windows):
        wid = f"window:{i+1}"
        wnode = ("window", wid)
        graph.add_edge(exterior, wnode)
        component_ids = set()
        feeder_ids = set()
        for pair_id in pair_ids:
            cid, fid, _ = contacts[pair_id]
            graph.add_edge(("component", cid), wnode)
            targets[cid].add(wid)
            component_ids.add(cid)
            feeder_ids.add(fid)
        records.append({"window_id": wid, "station_id": sid,
                        "external_feeder_node_ids": sorted(feeder_ids),
                        "semantics": "route_entries_not_node_ownership",
                        "component_ids": sorted(component_ids), "pair_edge_ids": sorted(pair_ids)})
    planar, embedding = nx.check_planarity(graph)
    witnesses = []
    for a, b in combinations(sorted(targets), 2):
        common = sorted(targets[a] & targets[b])
        if len(common) >= 3:
            witnesses.append({"component_ids": [a, b], "window_ids": common[:3]})
    order = [v[1] for v in embedding.neighbors_cw_order(exterior)] if planar else []
    return {"windows": records, "coarse_boundary_planar": planar,
            "two_components_three_windows_witnesses": witnesses,
            "boundary_cyclic_order_candidate": order,
            "geometric_layout_verified": False,
            "outside_corridors_verified": False,
            "primary_side_assignment_verified": False}


def _partitions(pair_ids, contacts, limit, enumeration_limit):
    """Split route entries; repeated feeder references never create new nodes."""
    whole = frozenset(pair_ids)
    if len(whole) < 2:
        return
    seen = set()
    def normalize(left):
        right = whole-left
        if not left or not right:
            return None
        pair = tuple(sorted((tuple(sorted(left)), tuple(sorted(right)))))
        if pair in seen:
            return None
        seen.add(pair)
        return pair
    by_component = defaultdict(set)
    for pair_id in sorted(whole):
        by_component[contacts[pair_id][0]].add(pair_id)
    seeds = [frozenset(by_component[k]) for k in sorted(by_component)]
    seeds.extend(frozenset((pair_id,)) for pair_id in sorted(whole))
    count = 0
    for seed in seeds:
        pair = normalize(seed)
        if pair:
            yield pair
            count += 1
            if count >= limit:
                return
    ordered = sorted(whole)
    # Enumerate only small windows, and never enumerate beyond the caller budget.
    if len(ordered) <= enumeration_limit:
        for size in range(1, len(ordered)):
            for tail in combinations(ordered[1:], size-1):
                pair = normalize(frozenset((ordered[0], *tail)))
                if pair:
                    yield pair
                    count += 1
                    if count >= limit:
                        return


def _window_candidates(external_ids, contacts, options):
    baseline = _canonical_windows((sid, [p for p, (_, _, owner) in contacts.items() if owner == sid]) for sid in external_ids)
    first = _window_result(baseline, contacts)
    evaluated = {baseline: first}
    frontier = [baseline]
    budget_hit = False
    for depth in range(options.max_window_splits):
        if options.window_search_policy == "first_feasible" and any(result["coarse_boundary_planar"] for result in evaluated.values()):
            break
        next_frontier = []
        quota = min(options.window_search_budget,
                    1 + ceil(options.window_search_budget/options.max_window_splits)*(depth+1))
        for plan in frontier:
            for i, (sid, pair_ids) in enumerate(plan):
                for a, b in _partitions(pair_ids, contacts, options.window_search_budget, options.partition_enumeration_limit):
                    candidate = _canonical_windows((*plan[:i], *plan[i+1:], (sid, a), (sid, b)))
                    if candidate in evaluated:
                        continue
                    if len(evaluated) >= quota:
                        budget_hit = True
                        break
                    evaluated[candidate] = _window_result(candidate, contacts)
                    next_frontier.append(candidate)
                if len(evaluated) >= quota:
                    break
            if len(evaluated) >= quota:
                break
        def priority(plan):
            result = evaluated[plan]
            return (not result["coarse_boundary_planar"],
                    len(result["two_components_three_windows_witnesses"]), len(plan), plan)
        frontier = sorted(next_frontier, key=priority)[:options.window_beam_width]
        if not frontier:
            break
    def rank(item):
        plan, result = item
        metrics = {"coarse_nonplanarity": int(not result["coarse_boundary_planar"]),
                   "window_count": len(plan), "simple_obstructions": len(result["two_components_three_windows_witnesses"]),
                   "peak_pair_load": max((len(w["pair_edge_ids"]) for w in result["windows"]), default=0)}
        return tuple(metrics[k] for k in options.window_score_order), plan
    ranked = sorted(evaluated.items(), key=rank)
    found = any(result["coarse_boundary_planar"] for result in evaluated.values())
    return {"baseline": first, "candidates": [r for _, r in ranked[:options.window_candidate_limit]],
            "evaluated_count": len(evaluated), "search_budget": options.window_search_budget,
            "bounded_search": True, "depth_quota_reached": budget_hit,
            "budget_limit_reached": len(evaluated) >= options.window_search_budget,
            "max_window_splits": options.max_window_splits,
            "outcome": "coarse_candidate_found" if found else "no_coarse_candidate_found_within_limits",
            "nonplanar_semantics": "single_contiguous_window_zero_crossing_condition_only",
            "unverified": ["original_component_embedding", "window_dimensions", "outside_corridors",
                           "primary_side_compatibility", "orthogonal_routes_and_labels"]}


def analyze_station_regions(source: DiagramSpec, *, options=None):
    """Analyze any explicitly selected station, retaining all projected relations."""
    options = options or RegionAnalysisOptions()
    requested_options = asdict(options)
    spec, stations, feeders, memberships, focus = _read_projection(source)
    options = replace(options,
        regions_per_side=options.regions_per_side or max(1, ceil((len(stations)-1)/4)),
        partition_enumeration_limit=options.partition_enumeration_limit or int(log2(options.window_search_budget+1))+1)
    owners = {fid: str(n.station_id) for fid, n in feeders.items()}
    pairs = sorted((e for e in spec.edges if e.kind == PAIR_KIND), key=lambda e: e.edge_id)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(feeders))
    pair_rows = []
    for edge in pairs:
        if edge.source not in feeders or edge.target not in feeders or edge.source == edge.target:
            raise ValueError(f"invalid feeder pair: {edge.edge_id}")
        if graph.has_edge(edge.source, edge.target):
            raise ValueError(f"duplicate aggregated pair: {edge.edge_id}")
        graph.add_edge(edge.source, edge.target, edge_id=edge.edge_id)
        pair_rows.append({"edge_id": edge.edge_id, "feeder_node_ids": [edge.source, edge.target],
                          "station_ids": [owners[edge.source], owners[edge.target]],
                          "switch_count": edge.attributes["switch_count"],
                          "source_switch_node_ids": edge.attributes["source_switch_node_ids"],
                          "source_edge_ids": edge.attributes["source_edge_ids"]})
    regions = []
    components = []
    component_of = {}
    for sid, station in sorted(stations.items()):
        member_ids = sorted(fid for fid in feeders if owners[fid] == sid)
        local = graph.subgraph(member_ids)
        component_ids = []
        for member_set in _component_sets(local):
            cid = "region-component:" + member_set[0]
            component_ids.append(cid)
            component_of.update({fid: cid for fid in member_set})
            sub = local.subgraph(member_set)
            components.append({"component_id": cid, "station_id": sid, "feeder_node_ids": member_set,
                               "internal_pair_edge_ids": sorted(data["edge_id"] for _, _, data in sub.edges(data=True)),
                               "cycle_rank": sub.number_of_edges()-len(sub)+1, "shape_kind": _shape(sub)})
        regions.append({"station_id": sid, "station_node_id": station.node_id, "station_name": station.label,
                        "is_focus": sid == focus, "feeder_node_ids": member_ids,
                        "component_ids": component_ids, "internal_pair_count": local.number_of_edges()})
    by_component = {row["component_id"]: row for row in components}
    boundary = defaultdict(lambda: defaultdict(list))
    feeder_targets = defaultdict(lambda: defaultdict(list))
    station_pairs = defaultdict(list)
    cross_graph = nx.Graph()
    contacts = {}
    nonfocus_pair_ids = []
    for edge in pairs:
        a, b = edge.source, edge.target
        if owners[a] == owners[b]:
            continue
        cross_graph.add_edge(a, b, edge_id=edge.edge_id)
        station_pairs[tuple(sorted((owners[a], owners[b])))].append(edge)
        for x, y in ((a, b), (b, a)):
            boundary[component_of[x]][owners[y]].append((x, y, edge))
            feeder_targets[x][owners[y]].append((y, edge.edge_id))
        if focus in (owners[a], owners[b]):
            a, b = (a, b) if owners[a] == focus else (b, a)
            contacts[edge.edge_id] = (component_of[a], b, owners[b])
        else:
            nonfocus_pair_ids.append(edge.edge_id)
    for cid, row in by_component.items():
        row["boundary_contacts"] = [{"station_id": sid,
            "local_feeder_node_ids": sorted({x for x, _, _ in links}),
            "remote_feeder_node_ids": sorted({y for _, y, _ in links}),
            "pair_edge_ids": sorted(e.edge_id for _, _, e in links),
            "switch_count": sum(e.attributes["switch_count"] for _, _, e in links)}
            for sid, links in sorted(boundary[cid].items())]
        row["has_any_tie"] = any(graph.degree(fid) for fid in row["feeder_node_ids"])
    station_links = [{"station_ids": list(key), "pair_count": len(edges),
                      "switch_count": sum(e.attributes["switch_count"] for e in edges),
                      "pair_edge_ids": sorted(e.edge_id for e in edges)}
                     for key, edges in sorted(station_pairs.items())]
    external = sorted(set(stations)-{focus})
    couplings = []
    core_components = [c for c in components if c["station_id"] == focus]
    for a, b in combinations(external, 2):
        shared_feed = sorted(fid for fid in feeders if owners[fid] == focus and a in feeder_targets[fid] and b in feeder_targets[fid])
        shared_comp = sorted(c["component_id"] for c in core_components
                             if {a, b} <= {x["station_id"] for x in c["boundary_contacts"]})
        couplings.append({"station_ids": [a, b], "shared_feeder_node_ids": shared_feed,
                          "shared_component_ids": shared_comp})
    loads = {sid: sum(r["pair_count"] for r in station_links if sid in r["station_ids"]) for sid in external}
    cross_groups = []
    for members in _component_sets(cross_graph):
        sub = cross_graph.subgraph(members)
        cross_groups.append({"feeder_node_ids": members,
            "pair_edge_ids": sorted(data["edge_id"] for _, _, data in sub.edges(data=True)),
            "cycle_rank": sub.number_of_edges()-len(sub)+1, "shape_kind": _shape(sub)})
    fanouts = [{"feeder_node_id": fid, "station_id": owners[fid],
                "partners": [{"station_id": sid, "feeder_node_ids": sorted(y for y, _ in links),
                              "pair_edge_ids": sorted(eid for _, eid in links),
                              "remote_component_ids": sorted({component_of[y] for y, _ in links})}
                             for sid, links in sorted(targets.items())]}
               for fid, targets in sorted(feeder_targets.items())
               if sum(len(v) for v in targets.values()) > 1]
    warnings = []
    if nonfocus_pair_ids:
        warnings.append("nonfocus_station_links_present_require_joint_outer_routing")
    route_demands = [{"pair_edge_id": e.edge_id,
                      "cross_region": owners[e.source] != owners[e.target],
                      "endpoints": [{"port_id": f"port:{e.edge_id}:{fid}", "feeder_node_id": fid,
                                     "station_id": owners[fid], "side": None, "point": None,
                                     "semantics": "drawing_anchor_not_physical_terminal"}
                                    for fid in (e.source, e.target)]} for e in pairs]
    return {"schema_name": "gridsketch.station-region-analysis", "schema_version": "2.0",
            "stage": "region_strategy_analysis", "geometric_layout_verified": False,
            "analysis_options": requested_options,
            "resolved_options": asdict(options),
            "automatic_option_basis": {"regions_per_side": "ceil(external_station_count/4)",
                                       "partition_enumeration_limit": "largest n with 2**(n-1)-1 <= window_search_budget"},
            "option_schema": option_schema(RegionAnalysisOptions),
            "candidate_scope": "direction_and_boundary_seeds_not_joint_geometric_solution",
            "focus_station_id": focus,
            "source": {"diagram_id": source.diagram_id,
                       "run_id": source.metadata.get("run_id"), "snapshot_id": source.metadata.get("snapshot_id"),
                       "catalog": source.metadata.get("relation_source_path")},
            "totals": {"station_count": len(stations), "feeder_count": len(feeders),
                       "focus_feeder_count": sum(sid == focus for sid in owners.values()),
                       "pair_count": len(pairs), "cross_station_pair_count": cross_graph.number_of_edges(),
                       "internal_pair_count": len(pairs)-cross_graph.number_of_edges(),
                       "source_switch_count": sum(e.attributes["switch_count"] for e in pairs),
                       "membership_count": len(memberships)},
            "feeders": [{"node_id": fid, "raw_id": n.raw_id, "name": n.label, "station_id": owners[fid]}
                        for fid, n in sorted(feeders.items())],
            "regions": regions, "components": components, "pairs": pair_rows,
            "route_demands": route_demands,
            "memberships": [{"source_edge_id": eid, "feeder_node_id": fid, "station_id": owners[fid],
                            "display_semantics": "containment_not_electrical_link"}
                           for fid, eid in sorted(memberships.items())],
            "station_links": station_links, "cross_region_components": cross_groups,
            "shared_connection_groups": fanouts, "external_station_couplings": couplings,
            "direction_search": _direction_candidates(external, couplings, station_links, loads, options),
            "focus_boundary_search": _window_candidates(external, contacts, options),
            "warnings": warnings}
