"""Semantic handoff contract between the 2.3.1 SVG and 2.3.4 tracing.

The rendered SVG remains a visual artifact, but a single-line SVG also carries
an explicit, versioned copy of the physical incidence graph.  This module is
the only reader for that embedded contract.  It never treats SVG geometry or
display-projection edges as electrical topology.
"""

from __future__ import annotations

import base64
import binascii
import gzip
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from .diagrams import (
    DiagramEdge,
    DiagramNode,
    DiagramSpec,
    _from_topology_edge,
    _from_topology_node,
    build_supply_trace_diagram,
    resolve_target_node,
    resolve_target_node_interactive,
)
from .models import (
    EquipmentOperatingState,
    EquipmentState,
    IncidenceTopology,
    NodeKey,
    NodeKind,
    NodeScope,
    OperatingBasis,
    OperatingSnapshot,
    TopologyEdge,
    TopologyEdgeKind,
    TopologyNode,
)
from .outputs import to_jsonable
from .trace import DEFAULT_TRACE_PATHS, trace_source_paths
from .feeder_context import scope_feeder_context


SVG_SEMANTIC_CONTRACT_ID = "gridsketch-topology-contract"
SVG_SEMANTIC_CONTRACT_VERSION = "1.0.0"
SVG_SEMANTIC_CONTRACT_KIND = "gridsketch.single_line.semantic_topology"
MAX_SEMANTIC_SVG_BYTES = 20 * 1024 * 1024
MAX_SEMANTIC_CONTRACT_BYTES = 256 * 1024 * 1024
_UNSAFE_SVG = re.compile(
    rb"<!DOCTYPE|<!ENTITY|<\s*script(?:\s|>)|<\s*foreignObject(?:\s|>)",
    re.IGNORECASE,
)
_PHYSICAL_EDGE_KINDS = frozenset(kind.value for kind in TopologyEdgeKind)


class SvgSemanticContractError(ValueError):
    """Raised when an SVG has no trustworthy physical-topology contract."""


@dataclass(frozen=True)
class SvgTraceInput:
    """Validated physical graph and state snapshot loaded from one SVG."""

    contract: Mapping[str, Any]
    topology: IncidenceTopology
    snapshot: OperatingSnapshot
    feeder_station: Mapping[str, str]


def build_svg_semantic_contract(
    spec: DiagramSpec,
    *,
    display_nodes: tuple[DiagramNode, ...],
    display_edges: tuple[DiagramEdge, ...],
    semantic_topology: IncidenceTopology | None = None,
    semantic_snapshot: OperatingSnapshot | None = None,
) -> dict[str, object]:
    """Build the authoritative handoff payload embedded in a 2.3.1 SVG."""

    if semantic_topology is not None:
        if semantic_topology.dataset_fingerprint != spec.dataset_fingerprint:
            raise SvgSemanticContractError(
                "semantic topology and diagram dataset fingerprints differ"
            )
        try:
            scoped_topology = scope_feeder_context(
                semantic_topology, spec, semantic_snapshot,
            )
        except ValueError as exc:
            raise SvgSemanticContractError(str(exc)) from exc
        states = semantic_snapshot.states_by_key if semantic_snapshot is not None else {}
        semantic_nodes = tuple(
            _from_topology_node(node, states)
            for node in scoped_topology.nodes
        )
        semantic_edges = tuple(
            _from_topology_edge(edge)
            for edge in scoped_topology.edges
        )
        topology_scope = "target_backup_feeder_context"
    else:
        semantic_nodes = spec.nodes
        semantic_edges = spec.edges
        topology_scope = "single_line_spec"

    return {
        "contract": SVG_SEMANTIC_CONTRACT_KIND,
        "contract_version": SVG_SEMANTIC_CONTRACT_VERSION,
        "kind": spec.kind,
        "diagram_id": spec.diagram_id,
        "schema_version": spec.schema_version,
        "dataset_fingerprint": spec.dataset_fingerprint,
        "public_api_version": spec.public_api_version,
        "context_version": spec.context_version,
        "schema_contract_version": spec.schema_contract_version,
        "roots": tuple(spec.roots),
        "metadata": spec.metadata,
        "nodes": tuple(
            to_jsonable(node)
            for node in sorted(semantic_nodes, key=lambda item: item.node_id)
        ),
        "edges": tuple(
            to_jsonable(edge)
            for edge in sorted(semantic_edges, key=lambda item: item.edge_id)
        ),
        "display": {
            "node_ids": tuple(node.node_id for node in sorted(display_nodes, key=lambda item: item.node_id)),
            "edge_ids": tuple(edge.edge_id for edge in sorted(display_edges, key=lambda item: item.edge_id)),
            "topology_basis": "physical_incidence_in_contract",
            "topology_scope": topology_scope,
        },
    }


def _read_svg_text(source: str | Path) -> tuple[str, Path | None]:
    is_raw_svg = isinstance(source, str) and source.lstrip().startswith("<")
    if not is_raw_svg:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SVG input does not exist: {path}")
        if path.stat().st_size > MAX_SEMANTIC_SVG_BYTES:
            raise SvgSemanticContractError("SVG input exceeds the 20 MiB safety limit")
        payload = path.read_bytes()
        if _UNSAFE_SVG.search(payload):
            raise SvgSemanticContractError("SVG input contains active or unsafe XML content")
        try:
            return payload.decode("utf-8-sig"), path
        except UnicodeDecodeError as exc:
            raise SvgSemanticContractError("SVG input is not valid UTF-8") from exc
    if _UNSAFE_SVG.search(source.encode("utf-8")):
        raise SvgSemanticContractError("SVG input contains active or unsafe XML content")
    return source, None


def _as_sequence(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (tuple, list)):
        raise SvgSemanticContractError(f"{field_name} must be an array")
    return tuple(value)


def _as_string(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise SvgSemanticContractError(f"{field_name} must be a non-empty string")
    return value


def validate_svg_semantic_contract(
    payload: Mapping[str, object],
    *,
    svg_fingerprint: str | None = None,
) -> Mapping[str, object]:
    """Validate IDs, physical edge kinds and version/fingerprint handshake."""

    if payload.get("contract") != SVG_SEMANTIC_CONTRACT_KIND:
        raise SvgSemanticContractError("unsupported SVG semantic contract kind")
    if payload.get("contract_version") != SVG_SEMANTIC_CONTRACT_VERSION:
        raise SvgSemanticContractError(
            f"unsupported SVG semantic contract version: {payload.get('contract_version')!r}"
        )
    kind = _as_string(payload.get("kind"), "kind")
    if kind != "single_line":
        raise SvgSemanticContractError(f"semantic contract kind must be single_line, got {kind!r}")
    fingerprint = _as_string(payload.get("dataset_fingerprint"), "dataset_fingerprint")
    if svg_fingerprint and fingerprint != svg_fingerprint:
        raise SvgSemanticContractError("SVG root fingerprint and semantic contract fingerprint differ")

    node_values = _as_sequence(payload.get("nodes"), "nodes")
    edge_values = _as_sequence(payload.get("edges"), "edges")
    node_ids: set[str] = set()
    for index, raw_node in enumerate(node_values):
        if not isinstance(raw_node, Mapping):
            raise SvgSemanticContractError(f"nodes[{index}] must be an object")
        node_id = _as_string(raw_node.get("node_id"), f"nodes[{index}].node_id")
        if node_id in node_ids:
            raise SvgSemanticContractError(f"duplicate semantic node ID: {node_id}")
        node_ids.add(node_id)
        raw_id = _as_string(raw_node.get("raw_id"), f"nodes[{index}].raw_id")
        scope = _as_string(raw_node.get("scope"), f"nodes[{index}].scope")
        node_kind = _as_string(raw_node.get("kind"), f"nodes[{index}].kind")
        try:
            expected_id = NodeKey(NodeScope(scope), NodeKind(node_kind), raw_id).stable_id
        except (TypeError, ValueError) as exc:
            raise SvgSemanticContractError(f"invalid semantic node at index {index}") from exc
        if node_id != expected_id:
            raise SvgSemanticContractError(
                f"node ID does not match scope/kind/raw_id: {node_id!r} != {expected_id!r}"
            )

    for index, raw_edge in enumerate(edge_values):
        if not isinstance(raw_edge, Mapping):
            raise SvgSemanticContractError(f"edges[{index}] must be an object")
        edge_id = _as_string(raw_edge.get("edge_id"), f"edges[{index}].edge_id")
        source = _as_string(raw_edge.get("source"), f"edges[{index}].source")
        target = _as_string(raw_edge.get("target"), f"edges[{index}].target")
        if source not in node_ids or target not in node_ids:
            raise SvgSemanticContractError(f"edge {edge_id} references an unknown node")
        if raw_edge.get("physical") is not True:
            continue
        edge_kind = _as_string(raw_edge.get("kind"), f"edges[{index}].kind")
        if edge_kind not in _PHYSICAL_EDGE_KINDS:
            raise SvgSemanticContractError(f"unsupported physical edge kind: {edge_kind}")

    roots = _as_sequence(payload.get("roots"), "roots")
    for root in roots:
        root_id = _as_string(root, "roots[]")
        if root_id not in node_ids:
            raise SvgSemanticContractError(f"root references an unknown node: {root_id}")
    return payload


def load_svg_semantic_contract(source: str | Path) -> Mapping[str, object]:
    """Load and validate the embedded semantic contract from an SVG."""

    text, _ = _read_svg_text(source)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SvgSemanticContractError(f"SVG XML could not be parsed: {exc}") from exc
    root_fingerprint = root.attrib.get("data-fingerprint")
    metadata = next(
        (
            element
            for element in root.iter()
            if element.attrib.get("id") == SVG_SEMANTIC_CONTRACT_ID
        ),
        None,
    )
    if metadata is None:
        raise SvgSemanticContractError(
            f"SVG is missing <metadata id=\"{SVG_SEMANTIC_CONTRACT_ID}\">"
        )
    raw_text = "".join(metadata.itertext()).strip()
    if metadata.attrib.get("data-encoding") == "gzip+base64":
        try:
            compressed = base64.b64decode(raw_text, validate=True)
            decoded = gzip.decompress(compressed)
        except (binascii.Error, OSError, EOFError) as exc:
            raise SvgSemanticContractError(
                "SVG semantic metadata gzip+base64 payload is invalid"
            ) from exc
        if len(decoded) > MAX_SEMANTIC_CONTRACT_BYTES:
            raise SvgSemanticContractError(
                "SVG semantic metadata exceeds the 256 MiB safety limit"
            )
        try:
            raw_text = decoded.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SvgSemanticContractError(
                "SVG semantic metadata is not valid UTF-8"
            ) from exc
    elif metadata.attrib.get("data-encoding"):
        raise SvgSemanticContractError(
            f"unsupported SVG semantic metadata encoding: {metadata.attrib.get('data-encoding')!r}"
        )
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SvgSemanticContractError("SVG semantic metadata is not valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise SvgSemanticContractError("SVG semantic metadata must be a JSON object")
    return validate_svg_semantic_contract(payload, svg_fingerprint=root_fingerprint)


def _parse_datetime(value: object) -> datetime | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise SvgSemanticContractError("observation_time must be an ISO string")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SvgSemanticContractError(f"invalid observation_time: {value!r}") from exc


def _topology_from_contract(payload: Mapping[str, object]) -> IncidenceTopology:
    nodes: list[object] = []
    keys_by_id: dict[str, NodeKey] = {}
    for raw_node in _as_sequence(payload["nodes"], "nodes"):
        assert isinstance(raw_node, Mapping)
        raw_id = _as_string(raw_node["raw_id"], "node.raw_id")
        key = NodeKey(
            NodeScope(_as_string(raw_node["scope"], "node.scope")),
            NodeKind(_as_string(raw_node["kind"], "node.kind")),
            raw_id,
        )
        keys_by_id[_as_string(raw_node["node_id"], "node.node_id")] = key
        attributes = raw_node.get("attributes")
        if not isinstance(attributes, Mapping):
            attributes = {}
        source_rows = raw_node.get("source_row_ids") or ()
        nodes.append(
            TopologyNode(
                key=key,
                name=raw_node.get("label") or None,
                equipment_type_code=attributes.get("equipment_type_code"),
                equipment_type_name=attributes.get("equipment_type_name"),
                feeder_id=raw_node.get("feeder_id"),
                station_id=raw_node.get("station_id"),
                room_id=attributes.get("room_id"),
                voltage_type_code=attributes.get("voltage_type_code"),
                source_row_ids=tuple(str(value) for value in source_rows),
            )
        )

    edges: list[TopologyEdge] = []
    seen_edges: set[str] = set()
    for raw_edge in _as_sequence(payload["edges"], "edges"):
        assert isinstance(raw_edge, Mapping)
        if raw_edge.get("physical") is not True:
            continue
        edge_id = _as_string(raw_edge["edge_id"], "edge.edge_id")
        if edge_id in seen_edges:
            raise SvgSemanticContractError(f"duplicate semantic edge ID: {edge_id}")
        seen_edges.add(edge_id)
        try:
            source = keys_by_id[_as_string(raw_edge["source"], "edge.source")]
            target = keys_by_id[_as_string(raw_edge["target"], "edge.target")]
            edge_kind = TopologyEdgeKind(_as_string(raw_edge["kind"], "edge.kind"))
        except (KeyError, TypeError, ValueError) as exc:
            raise SvgSemanticContractError(f"invalid physical edge: {edge_id}") from exc
        source_rows = raw_edge.get("source_row_ids") or ()
        edges.append(
            TopologyEdge(
                edge_id=edge_id,
                kind=edge_kind,
                source=source,
                target=target,
                source_row_ids=tuple(str(value) for value in source_rows),
            )
        )

    return IncidenceTopology(
        dataset_fingerprint=_as_string(payload["dataset_fingerprint"], "dataset_fingerprint"),
        public_api_version=_as_string(payload["public_api_version"], "public_api_version"),
        context_version=_as_string(payload["context_version"], "context_version"),
        schema_contract_version=_as_string(
            payload["schema_contract_version"], "schema_contract_version"
        ),
        nodes=tuple(nodes),
        edges=tuple(edges),
    )


def _snapshot_from_contract(
    payload: Mapping[str, object],
    topology: IncidenceTopology,
) -> OperatingSnapshot:
    states: list[EquipmentOperatingState] = []
    for raw_node in _as_sequence(payload["nodes"], "nodes"):
        assert isinstance(raw_node, Mapping)
        node_id = _as_string(raw_node["node_id"], "node.node_id")
        key = next((item.key for item in topology.nodes if item.key.stable_id == node_id), None)
        if key is None or key.kind is not NodeKind.EQUIPMENT:
            continue
        attrs = raw_node.get("attributes")
        if not isinstance(attrs, Mapping) or "operating_state" not in attrs:
            continue
        try:
            state = EquipmentState(_as_string(attrs["operating_state"], "operating_state"))
            basis = OperatingBasis(_as_string(attrs.get("operating_basis"), "operating_basis"))
        except (TypeError, ValueError) as exc:
            raise SvgSemanticContractError(f"invalid operating state for {node_id}") from exc
        source_rows = attrs.get("state_source_row_ids") or ()
        states.append(
            EquipmentOperatingState(
                equipment_key=key,
                state=state,
                basis=basis,
                assumed=bool(attrs.get("state_assumed", False)),
                observation_time=_parse_datetime(attrs.get("observation_time")),
                source_row_ids=tuple(str(value) for value in source_rows),
            )
        )
    observation_times = {
        item.observation_time for item in states if item.observation_time is not None
    }
    observation_time = next(iter(observation_times)) if len(observation_times) == 1 else None
    return OperatingSnapshot(
        dataset_fingerprint=topology.dataset_fingerprint,
        observation_time=observation_time,
        equipment_states=tuple(states),
    )


def load_svg_trace_input(source: str | Path) -> SvgTraceInput:
    """Load one 2.3.1 SVG as a validated supply_trace trace input."""

    payload = load_svg_semantic_contract(source)
    topology = _topology_from_contract(payload)
    snapshot = _snapshot_from_contract(payload, topology)
    metadata = payload.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    feeder_id = metadata.get("feeder_id")
    station_id = metadata.get("start_station_id")
    feeder_station = (
        {str(feeder_id): str(station_id)}
        if feeder_id and station_id
        else {}
    )
    return SvgTraceInput(
        contract=payload,
        topology=topology,
        snapshot=snapshot,
        feeder_station=feeder_station,
    )


def build_supply_trace_from_svg(
    source: str | Path,
    target_selector: str,
    *,
    mode: str = "definite",
    max_paths: int = DEFAULT_TRACE_PATHS,
    target_feeder_selector: str | None = None,
    interactive_target_selection: bool = False,
    target_selection_output: Callable[[str], None] | None = None,
) -> tuple[DiagramSpec, object, SvgTraceInput]:
    """Trace and build a supply_trace spec from a 2.3.1 semantic SVG contract."""

    trace_input = load_svg_trace_input(source)
    if interactive_target_selection:
        target = resolve_target_node_interactive(
            trace_input.topology,
            target_selector,
            feeder_selector=target_feeder_selector,
            output_func=target_selection_output or print,
        )
    else:
        target = resolve_target_node(
            trace_input.topology,
            target_selector,
            feeder_selector=target_feeder_selector,
        )
    from .trace_targets import is_supported_target_type, TARGET_TYPE_WARNING

    if not is_supported_target_type(target.equipment_type_code):
        raise ValueError(TARGET_TYPE_WARNING)
    result = trace_source_paths(
        trace_input.topology,
        trace_input.snapshot,
        target.key,
        mode=mode,
        max_paths=max_paths,
        feeder_station=trace_input.feeder_station,
    )
    spec = build_supply_trace_diagram(
        trace_input.topology,
        trace_input.snapshot,
        result,
        complete=True,
    )
    metadata = {
        **spec.metadata,
        "input_mode": "single_line_svg_semantic_contract",
        "source_diagram_id": trace_input.contract["diagram_id"],
        "source_contract_version": trace_input.contract["contract_version"],
        "source_topology_scope": (
            trace_input.contract.get("display", {}).get("topology_scope", "unknown")
            if isinstance(trace_input.contract.get("display"), Mapping)
            else "unknown"
        ),
    }
    from dataclasses import replace

    return replace(spec, metadata=metadata), result, trace_input


__all__ = [
    "MAX_SEMANTIC_CONTRACT_BYTES",
    "MAX_SEMANTIC_SVG_BYTES",
    "SVG_SEMANTIC_CONTRACT_ID",
    "SVG_SEMANTIC_CONTRACT_KIND",
    "SVG_SEMANTIC_CONTRACT_VERSION",
    "SvgSemanticContractError",
    "SvgTraceInput",
    "build_supply_trace_from_svg",
    "build_svg_semantic_contract",
    "load_svg_semantic_contract",
    "load_svg_trace_input",
    "validate_svg_semantic_contract",
]
