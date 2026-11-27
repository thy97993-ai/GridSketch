"""Build the evidence-preserving equipment/terminal/connectivity incidence graph."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Iterable

from grid_model import (
    CatalogEntity,
    EntityKey,
    EntityKind,
    GridScope,
    RelationType,
    UnresolvedReason,
)

from .adapter import ContextAdapter
from .models import (
    Diagnostic,
    DiagnosticSeverity,
    GraphBuildResult,
    IncidenceTopology,
    NodeKey,
    NodeKind,
    NodeScope,
    TopologyEdge,
    TopologyEdgeKind,
    TopologyNode,
)


_SCOPE_MAP = {
    GridScope.DISTRIBUTION: NodeScope.DISTRIBUTION,
    GridScope.TRANSMISSION: NodeScope.TRANSMISSION,
    GridScope.SHARED: NodeScope.SHARED,
}

_KIND_MAP = {
    EntityKind.EQUIPMENT: NodeKind.EQUIPMENT,
    EntityKind.LINE_END: NodeKind.LINE_END,
    EntityKind.TERMINAL: NodeKind.TERMINAL,
    EntityKind.CONNECTIVITY_NODE: NodeKind.CONNECTIVITY_NODE,
}


def _node_key(key: EntityKey) -> NodeKey | None:
    scope = _SCOPE_MAP.get(key.scope)
    kind = _KIND_MAP.get(key.kind)
    if scope is None or kind is None:
        return None
    return NodeKey(scope=scope, kind=kind, raw_id=key.raw_id)


def _node_sort_key(key: NodeKey) -> tuple[str, str, str]:
    return key.scope.value, key.kind.value, key.raw_id


def _text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    return str(value)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _consensus(
    variants: tuple[CatalogEntity, ...],
    attribute: str,
) -> str | None:
    values = {
        value
        for variant in variants
        if (value := _text(variant.get(attribute))) is not None
    }
    return next(iter(values)) if len(values) == 1 else None


def _consensus_name(variants: tuple[CatalogEntity, ...]) -> str | None:
    names = {entity.name for entity in variants if entity.name is not None}
    return next(iter(names)) if len(names) == 1 else None


def _type_names(adapter: ContextAdapter) -> dict[str, str]:
    candidates: dict[str, set[str]] = {}
    for row in adapter.rows("JBS_ZD_OBJECT"):
        code = _text(row.get("OBJ_CODE"))
        name = _text(row.get("OBJ_CNNAME"))
        if code is not None and name is not None:
            candidates.setdefault(code, set()).add(name)
    return {
        code: next(iter(names))
        for code, names in candidates.items()
        if len(names) == 1
    }


def _catalog_nodes(
    adapter: ContextAdapter,
) -> tuple[tuple[TopologyNode, ...], tuple[Diagnostic, ...]]:
    catalog = adapter.context.catalog
    type_names = _type_names(adapter)
    nodes: list[TopologyNode] = []
    diagnostics: list[Diagnostic] = []
    for public_kind in (
        EntityKind.EQUIPMENT,
        EntityKind.LINE_END,
        EntityKind.TERMINAL,
        EntityKind.CONNECTIVITY_NODE,
    ):
        directory = catalog.directory(public_kind)
        for public_key in directory.keys():
            key = _node_key(public_key)
            if key is None:
                continue
            variants = directory.all_matches(public_key)
            source_row_ids = _ordered_unique(
                row_id
                for entity in variants
                for row_id in entity.source_row_ids
            )
            if len(variants) > 1:
                diagnostics.append(
                    Diagnostic(
                        code="CATALOG_ENTITY_AMBIGUOUS",
                        severity=DiagnosticSeverity.ERROR,
                        subject=key.stable_id,
                        message=(
                            "logical entity has conflicting catalog variants; "
                            "only attributes shared by every variant are retained"
                        ),
                        source_row_ids=source_row_ids,
                    )
                )
            type_code = _consensus(variants, "EQUIP_TYPE")
            nodes.append(
                TopologyNode(
                    key=key,
                    name=_consensus_name(variants),
                    equipment_type_code=type_code,
                    equipment_type_name=type_names.get(type_code or ""),
                    feeder_id=_consensus(variants, "FEEDER_ID"),
                    station_id=_consensus(variants, "ST_ID"),
                    room_id=_consensus(variants, "DSUBSTATION_ID"),
                    voltage_type_code=_consensus(variants, "VOLTAGE_TYPE"),
                    source_row_ids=source_row_ids,
                    composite_switch_id=_consensus(variants, "COMPOSITESWITCH"),
                )
            )
    composite_members: dict[tuple[NodeScope, str], list[str]] = defaultdict(list)
    for node in nodes:
        if node.key.kind == NodeKind.EQUIPMENT and node.composite_switch_id:
            composite_members[(node.key.scope, node.composite_switch_id)].append(node.key.raw_id)
    nodes = [replace(node, composite_member_ids=tuple(sorted(
        composite_members.get((node.key.scope, node.key.raw_id), ())
    ))) if node.key.kind == NodeKind.EQUIPMENT else node for node in nodes]
    nodes.sort(key=lambda item: _node_sort_key(item.key))
    return tuple(nodes), tuple(diagnostics)


def _public_subject(key: EntityKey) -> str:
    return f"{key.scope.value}:{key.kind.value}:{key.raw_id}"


def _unresolved_diagnostics(adapter: ContextAdapter) -> tuple[Diagnostic, ...]:
    """Preserve every unresolved public relation instead of discarding it."""

    diagnostics: list[Diagnostic] = []
    for item in adapter.context.relations.unresolved_relations:
        candidate_keys = tuple(
            sorted(
                (
                    converted
                    for key in item.candidate_targets
                    if (converted := _node_key(key)) is not None
                ),
                key=_node_sort_key,
            )
        )
        if item.source_entity is not None:
            subject = _public_subject(item.source_entity)
        elif item.source_record is not None:
            subject = (
                f"record:{item.source_record.table_name}:"
                f"{item.source_record.row_id}"
            )
        else:
            subject = f"row:{item.source_row_id}"
        ambiguous = item.reason is UnresolvedReason.TARGET_KIND_AMBIGUOUS
        diagnostics.append(
            Diagnostic(
                code=(
                    "RELATION_TARGET_AMBIGUOUS"
                    if ambiguous
                    else "RELATION_TARGET_NOT_FOUND"
                ),
                severity=(
                    DiagnosticSeverity.ERROR
                    if ambiguous
                    else DiagnosticSeverity.WARNING
                ),
                subject=subject,
                message=(
                    f"{item.relation_type.value} has multiple target kinds"
                    if ambiguous
                    else f"{item.relation_type.value} target is absent from catalog"
                ),
                source_row_ids=(item.source_row_id,),
                raw_target_id=item.raw_target_id,
                candidate_node_keys=candidate_keys,
            )
        )
    return tuple(diagnostics)


def _edge_id(
    kind: TopologyEdgeKind,
    source: NodeKey,
    target: NodeKey,
) -> str:
    evidence_key = f"{kind.value}|{source.stable_id}|{target.stable_id}"
    return "incidence:" + evidence_key


def _relation_row_ids(
    adapter: ContextAdapter,
) -> dict[tuple[RelationType, EntityKey, EntityKey], tuple[str, ...]]:
    return {
        (edge.relation_type, edge.source, edge.target): edge.source_row_ids
        for edge in adapter.context.relations.entity_edges
        if edge.relation_type
        in (RelationType.TERMINAL_OWNER, RelationType.TERMINAL_CONNECTIVITY_NODE)
    }


def _terminal_source_rows(adapter: ContextAdapter, key: EntityKey) -> tuple[str, ...]:
    variants = adapter.context.catalog.terminals.all_matches(key)
    return _ordered_unique(
        row_id for entity in variants for row_id in entity.source_row_ids
    )


def _terminal_raw_target(
    adapter: ContextAdapter,
    key: EntityKey,
    attribute: str,
) -> str | None:
    return _consensus(
        adapter.context.catalog.terminals.all_matches(key),
        attribute,
    )


def _terminal_edges(
    adapter: ContextAdapter,
    known_nodes: set[NodeKey],
) -> tuple[tuple[TopologyEdge, ...], tuple[Diagnostic, ...]]:
    relations = adapter.context.relations
    row_ids_by_edge = _relation_row_ids(adapter)
    edges: list[TopologyEdge] = []
    diagnostics: list[Diagnostic] = []
    terminal_keys = sorted(
        adapter.context.catalog.terminals.keys(),
        key=lambda item: (item.scope.value, item.raw_id),
    )

    for terminal_public_key in terminal_keys:
        terminal_key = _node_key(terminal_public_key)
        if terminal_key is None:
            continue
        fallback_rows = _terminal_source_rows(adapter, terminal_public_key)

        owner_targets = relations.targets(
            terminal_public_key, RelationType.TERMINAL_OWNER
        )
        try:
            owner = relations.owner_by_terminal(terminal_public_key)
        except KeyError:
            owner = None
            diagnostics.append(
                Diagnostic(
                    code="TERMINAL_OWNER_AMBIGUOUS",
                    severity=DiagnosticSeverity.ERROR,
                    subject=terminal_key.stable_id,
                    message="terminal resolves to multiple owners; no owner edge added",
                    source_row_ids=fallback_rows,
                    raw_target_id=_terminal_raw_target(
                        adapter, terminal_public_key, "EQUIP_ID"
                    ),
                    candidate_node_keys=tuple(
                        sorted(
                            (
                                converted
                                for key in owner_targets
                                if (converted := _node_key(key)) is not None
                            ),
                            key=_node_sort_key,
                        )
                    ),
                )
            )
        if owner is None and len(owner_targets) <= 1:
            diagnostics.append(
                Diagnostic(
                    code="TERMINAL_OWNER_UNRESOLVED",
                    severity=DiagnosticSeverity.WARNING,
                    subject=terminal_key.stable_id,
                    message="terminal has no uniquely resolved owner; no owner edge added",
                    source_row_ids=fallback_rows,
                    raw_target_id=_terminal_raw_target(
                        adapter, terminal_public_key, "EQUIP_ID"
                    ),
                )
            )
        elif owner is not None:
            owner_key = _node_key(owner)
            if owner_key is None or owner_key.kind not in (
                NodeKind.EQUIPMENT,
                NodeKind.LINE_END,
            ):
                diagnostics.append(
                    Diagnostic(
                        code="TERMINAL_OWNER_KIND_UNSUPPORTED",
                        severity=DiagnosticSeverity.ERROR,
                        subject=terminal_key.stable_id,
                        message="resolved owner is not equipment or line_end",
                        source_row_ids=fallback_rows,
                        raw_target_id=owner.raw_id,
                    )
                )
            elif owner_key not in known_nodes:
                diagnostics.append(
                    Diagnostic(
                        code="TERMINAL_OWNER_NODE_MISSING",
                        severity=DiagnosticSeverity.ERROR,
                        subject=terminal_key.stable_id,
                        message="resolved owner is absent from topology nodes",
                        source_row_ids=fallback_rows,
                        raw_target_id=owner.raw_id,
                    )
                )
            else:
                kind = (
                    TopologyEdgeKind.EQUIPMENT_TERMINAL
                    if owner_key.kind is NodeKind.EQUIPMENT
                    else TopologyEdgeKind.LINE_END_TERMINAL
                )
                source_rows = row_ids_by_edge.get(
                    (RelationType.TERMINAL_OWNER, terminal_public_key, owner),
                    fallback_rows,
                )
                edges.append(
                    TopologyEdge(
                        edge_id=_edge_id(kind, owner_key, terminal_key),
                        kind=kind,
                        source=owner_key,
                        target=terminal_key,
                        source_row_ids=source_rows,
                    )
                )

        node_targets = relations.targets(
            terminal_public_key,
            RelationType.TERMINAL_CONNECTIVITY_NODE,
        )
        try:
            connectivity = relations.node_by_terminal(terminal_public_key)
        except KeyError:
            connectivity = None
            diagnostics.append(
                Diagnostic(
                    code="TERMINAL_CONNECTIVITY_NODE_AMBIGUOUS",
                    severity=DiagnosticSeverity.ERROR,
                    subject=terminal_key.stable_id,
                    message=(
                        "terminal resolves to multiple connectivity nodes; "
                        "no connectivity edge added"
                    ),
                    source_row_ids=fallback_rows,
                    raw_target_id=_terminal_raw_target(
                        adapter, terminal_public_key, "CONNECTIVITYNODE_ID"
                    ),
                    candidate_node_keys=tuple(
                        sorted(
                            (
                                converted
                                for key in node_targets
                                if (converted := _node_key(key)) is not None
                            ),
                            key=_node_sort_key,
                        )
                    ),
                )
            )
        if connectivity is None and len(node_targets) <= 1:
            diagnostics.append(
                Diagnostic(
                    code="TERMINAL_CONNECTIVITY_NODE_UNRESOLVED",
                    severity=DiagnosticSeverity.WARNING,
                    subject=terminal_key.stable_id,
                    message=(
                        "terminal has no uniquely resolved connectivity node; "
                        "no connectivity edge added"
                    ),
                    source_row_ids=fallback_rows,
                    raw_target_id=_terminal_raw_target(
                        adapter, terminal_public_key, "CONNECTIVITYNODE_ID"
                    ),
                )
            )
        elif connectivity is not None:
            connectivity_key = _node_key(connectivity)
            if (
                connectivity_key is None
                or connectivity_key.kind is not NodeKind.CONNECTIVITY_NODE
                or connectivity_key not in known_nodes
            ):
                diagnostics.append(
                    Diagnostic(
                        code="CONNECTIVITY_NODE_MISSING",
                        severity=DiagnosticSeverity.ERROR,
                        subject=terminal_key.stable_id,
                        message="resolved connectivity node is absent from topology",
                        source_row_ids=fallback_rows,
                        raw_target_id=connectivity.raw_id,
                    )
                )
            else:
                kind = TopologyEdgeKind.TERMINAL_CONNECTIVITY_NODE
                source_rows = row_ids_by_edge.get(
                    (
                        RelationType.TERMINAL_CONNECTIVITY_NODE,
                        terminal_public_key,
                        connectivity,
                    ),
                    fallback_rows,
                )
                edges.append(
                    TopologyEdge(
                        edge_id=_edge_id(kind, terminal_key, connectivity_key),
                        kind=kind,
                        source=terminal_key,
                        target=connectivity_key,
                        source_row_ids=source_rows,
                    )
                )

    edges.sort(
        key=lambda item: (
            item.kind.value,
            _node_sort_key(item.source),
            _node_sort_key(item.target),
        )
    )
    return tuple(edges), tuple(diagnostics)


def build_incidence_topology(adapter: ContextAdapter) -> GraphBuildResult:
    """Build only catalog-backed incidence nodes and direct relation edges.

    Missing and ambiguous references are emitted as diagnostics. They never
    trigger an inferred edge, a guessed owner, or a guessed connectivity node.
    """

    nodes, catalog_diagnostics = _catalog_nodes(adapter)
    edges, terminal_diagnostics = _terminal_edges(
        adapter,
        {node.key for node in nodes},
    )
    topology = IncidenceTopology(
        dataset_fingerprint=adapter.dataset_fingerprint,
        public_api_version=adapter.public_api_version,
        context_version=adapter.context_version,
        schema_contract_version=adapter.schema_contract_version,
        nodes=nodes,
        edges=edges,
    )
    diagnostics = tuple(
        sorted(
            (
                *catalog_diagnostics,
                *_unresolved_diagnostics(adapter),
                *terminal_diagnostics,
            ),
            key=lambda item: (
                item.severity.value,
                item.code,
                item.subject,
                item.source_row_ids,
            ),
        )
    )
    return GraphBuildResult(topology=topology, diagnostics=diagnostics)
