"""Shared physical feeder context selection; no SVG, layout or routing work."""
from __future__ import annotations

from collections import deque
from .diagrams import DiagramSpec
from .models import (IncidenceTopology, OperatingSnapshot, NodeKey, NodeKind,
                     NodeScope, EquipmentState)


def scope_feeder_context(
    topology: IncidenceTopology,
    spec: DiagramSpec,
    snapshot: OperatingSnapshot | None = None,
) -> IncidenceTopology:
    """Keep the target/backup feeder subgraph and all transmission context."""

    # Cache both lookup maps once.  ``IncidenceTopology.nodes_by_key`` is an
    # immutable property, but its defensive implementation materialises a
    # fresh mapping on every access.  This function walks every open-switch
    # terminal in the full task-one snapshot; looking up an owner through the
    # property inside that nested loop otherwise rebuilds a ~180k-entry dict
    # repeatedly and turns SVG metadata generation into a near-quadratic step.
    keys_by_id = {node.key.stable_id: node.key for node in topology.nodes}
    nodes_by_key = {node.key: node for node in topology.nodes}
    adjacency: dict[NodeKey, set[NodeKey]] = {
        node.key: set() for node in topology.nodes
    }
    for edge in topology.edges:
        adjacency[edge.source].add(edge.target)
        adjacency[edge.target].add(edge.source)

    target_feeder = str(spec.metadata.get("feeder_id") or "")
    states = snapshot.states_by_key if snapshot is not None else {}
    switch_codes = frozenset({"1321", "1322", "1705", "1706", "1707", "1708", "1709"})
    feeder_links: dict[str, set[str]] = {}
    for node in topology.nodes:
        if (
            node.key.kind is not NodeKind.EQUIPMENT
            or node.equipment_type_code not in switch_codes
            or getattr(states.get(node.key), "state", None) is not EquipmentState.OPEN
        ):
            continue
        side_feeders: set[str] = set()
        for terminal in adjacency[node.key]:
            if terminal.kind is not NodeKind.TERMINAL:
                continue
            for connectivity in adjacency[terminal]:
                if connectivity.kind is not NodeKind.CONNECTIVITY_NODE:
                    continue
                for side_terminal in adjacency[connectivity]:
                    if side_terminal.kind is not NodeKind.TERMINAL:
                        continue
                    for owner_key in adjacency[side_terminal]:
                        owner = nodes_by_key[owner_key]
                        if (
                            owner.key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END}
                            and owner.feeder_id
                        ):
                            side_feeders.add(owner.feeder_id)
        if node.feeder_id:
            side_feeders.add(node.feeder_id)
        for feeder in side_feeders:
            feeder_links.setdefault(feeder, set()).update(
                other for other in side_feeders if other != feeder
            )

    selected_feeders = {target_feeder} if target_feeder else set()
    queue = deque(sorted(selected_feeders))
    while queue:
        feeder = queue.popleft()
        for neighbour in sorted(feeder_links.get(feeder, ())):
            if neighbour not in selected_feeders:
                selected_feeders.add(neighbour)
                queue.append(neighbour)
    seed_keys = {
        node.key
        for node in topology.nodes
        if node.key.kind in {NodeKind.EQUIPMENT, NodeKind.LINE_END}
        and node.feeder_id in selected_feeders
    }
    if not seed_keys:
        seed_keys = {
            keys_by_id[node.node_id]
            for node in spec.nodes
            if node.node_id in keys_by_id
        }
    selected = {
        keys_by_id[node.node_id]
        for node in spec.nodes
        if node.node_id in keys_by_id
    }
    selected.update(seed_keys)
    selected.update(
        node.key for node in topology.nodes if node.key.scope is NodeScope.TRANSMISSION
    )
    for node in topology.nodes:
        if node.key.scope is not NodeScope.TRANSMISSION:
            continue
        if node.key.kind is not NodeKind.TERMINAL:
            continue
        selected.update(
            neighbour
            for neighbour in adjacency[node.key]
            if neighbour.kind is NodeKind.CONNECTIVITY_NODE
        )

    if not seed_keys:
        raise ValueError(
            "semantic topology has no feeder equipment corresponding to the single-line view"
        )

    nodes = tuple(node for node in topology.nodes if node.key in selected)
    edges = tuple(
        edge
        for edge in topology.edges
        if edge.source in selected and edge.target in selected
    )
    return IncidenceTopology(
        dataset_fingerprint=topology.dataset_fingerprint,
        public_api_version=topology.public_api_version,
        context_version=topology.context_version,
        schema_contract_version=topology.schema_contract_version,
        nodes=nodes,
        edges=edges,
    )



__all__ = ["scope_feeder_context"]
