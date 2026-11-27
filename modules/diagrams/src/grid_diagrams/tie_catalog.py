"""Read model relationship's full-state catalog; this module does not detect ties."""
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

from .models import (EquipmentOperatingState, EquipmentState, NodeKey, NodeKind,
                     NodeScope, OperatingBasis, TieAssessment, TieAuditClass,
                     TieRelation, TieSideEvidence)


@dataclass(frozen=True)
class CatalogRelation(TieRelation):
    relation_id: str = ""
    switch_name: str = ""
    switch_type: str = ""
    room_id: str | None = None
    room_name: str | None = None
    feeder_a_name: str = ""
    feeder_b_name: str = ""
    side_a: dict = field(default_factory=dict)
    side_b: dict = field(default_factory=dict)
    state_evidence: dict = field(default_factory=dict)
    catalog_operating_state: str = ""
    catalog_operating_basis: str = ""
    display_eligible: bool = False
    confirmed_identity: bool = False
    effective_state: dict = field(default_factory=dict)
    state_view: str = "catalog"

    @property
    def switch_id(self):
        return self.switch_key.raw_id


@dataclass(frozen=True)
class TieRelationCatalog:
    feeders: tuple[dict, ...]
    functional_relations: tuple[CatalogRelation, ...]
    assessments: tuple[TieAssessment, ...]
    source_path: Path
    source_status: str
    source_schema_version: str
    run_id: str
    snapshot_id: str
    diagnostics: tuple = ()
    state_view: str = "catalog"

    @property
    def confirmed_relations(self):
        return tuple(r for r in self.functional_relations if r.confirmed_identity)

    @property
    def display_relations(self):
        return tuple(r for r in self.functional_relations
                     if r.display_eligible and r.feeder_a_id != r.feeder_b_id)

    @property
    def confirmed_switch_count(self):
        return len({r.switch_key for r in self.confirmed_relations})

    @property
    def confirmed_feeder_pair_count(self):
        return len({r.canonical_pair for r in self.confirmed_relations})

    @property
    def functional_switch_count(self):
        return len({r.switch_key for r in self.functional_relations})

    @property
    def functional_feeder_pair_count(self):
        return len({r.canonical_pair for r in self.functional_relations})

    @property
    def functional_state_class_counts(self):
        from collections import Counter
        return dict(Counter(r.classification.value for r in self.functional_relations))


def _key(raw_id: str, kind=NodeKind.EQUIPMENT):
    return NodeKey(NodeScope.DISTRIBUTION, kind, raw_id)


def _side(side: dict) -> TieSideEvidence:
    path = tuple(_key(v[2:], NodeKind.CONNECTIVITY_NODE if v.startswith("N:")
                      else NodeKind.EQUIPMENT) for v in side["representative_path"])
    return TieSideEvidence(
        connectivity_node_key=_key(side["node_id"], NodeKind.CONNECTIVITY_NODE),
        adjacent_equipment_keys=tuple(_key(e) for e in side["adjacent_equipment_ids"]),
        feeder_ids=tuple(side["feeder_ids"]),
        source_anchor_keys=tuple(_key(n, NodeKind.CONNECTIVITY_NODE)
                                 for n in side["source_node_ids"]),
        representative_source_path_keys=path,
        feeder_identity_basis="model_relation_catalog",
    )


def load_feeder_tie_catalog(path: str | Path, *, expected_run_id: str | None = None,
                            expected_snapshot_id: str | None = None,
                            state_view: str = "auto") -> TieRelationCatalog:
    if path is None:
        raise ValueError("tie_relation/station_total require feeder-tie-catalog.json from model relationship")
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if (payload.get("schema_name") != "gridsketch.feeder-ties"
            or payload.get("schema_version") not in {"1.0.0", "1.1.0"}):
        raise ValueError("unsupported feeder-tie catalog schema")
    if state_view not in {"auto", "catalog", "effective"}:
        raise ValueError("unsupported state_view")
    enriched = payload["schema_version"] == "1.1.0"
    if state_view == "auto":
        state_view = "effective" if enriched else "catalog"
    if state_view == "effective" and not enriched:
        raise ValueError("legacy catalog has no effective state layer")
    if enriched and payload.get("state_scope") != "post_rectification_effective_state":
        raise ValueError("invalid effective state scope")
    for field_name, expected in (("run_id", expected_run_id), ("snapshot_id", expected_snapshot_id)):
        if expected is not None and payload[field_name] != expected:
            raise ValueError(f"feeder-tie catalog {field_name} differs from selected input")
    relations = []
    assessments = []
    try:
        for row in payload["relations"]:
            state = row["operating_state"]
            if state not in {"open", "closed", "assumed_closed", "unknown", "conflict"}:
                raise ValueError(f"unsupported operating_state: {state}")
            if not isinstance(row["display_eligible"], bool) or not isinstance(row["confirmed_identity"], bool):
                raise ValueError("catalog projection flags must be booleans")
            if row["display_eligible"] and state in {"unknown", "conflict"}:
                raise ValueError("unknown/conflicting relations cannot enter deterministic diagrams")
            evidence = row["state_evidence"]
            effective = row.get("effective_state", {})
            if enriched:
                if (effective.get("run_id") != payload["run_id"]
                        or effective.get("snapshot_id") != payload["snapshot_id"]):
                    raise ValueError("effective state run/snapshot mismatch")
                if not isinstance(effective.get("overridden"), bool):
                    raise ValueError("invalid effective state override flag")
                if effective["overridden"]:
                    if (effective.get("state") != "open"
                            or effective.get("basis") != "applied_operational_rectification"
                            or not effective.get("action_id") or not effective.get("plan_id")):
                        raise ValueError("invalid effective state action")
                elif (effective.get("state") != state
                      or effective.get("basis") != row["operating_basis"]):
                    raise ValueError("effective state without action differs from catalog")
            switch = _key(row["switch_id"])
            basis = OperatingBasis(row["operating_basis"])
            operating = EquipmentOperatingState(
                equipment_key=switch,
                state=EquipmentState("closed" if state == "assumed_closed" else
                                     "unknown" if state == "conflict" else state),
                basis=basis, assumed=evidence["defaulted"],
                observation_time=(datetime.fromisoformat(evidence["observation_time"])
                                  if evidence["observation_time"] else None),
                source_row_ids=tuple(evidence["source_row_ids"]),
                raw_states=tuple(evidence["raw_values"]),
            )
            sides = (_side(row["side_a"]), _side(row["side_b"]))
            relation = CatalogRelation(
                switch_key=switch, feeder_a_id=row["feeder_a"]["feeder_id"],
                feeder_b_id=row["feeder_b"]["feeder_id"],
                side_node_keys=tuple(s.connectivity_node_key for s in sides),
                operating_state=operating, classification=TieAuditClass(row["classification"]),
                source_row_ids=tuple(evidence["source_row_ids"]),
                relation_sources=("model_relation_catalog",), relation_id=row["relation_id"],
                switch_name=row["switch_name"], switch_type=row["switch_type"],
                room_id=row["room_id"], room_name=row["room_name"],
                feeder_a_name=row["feeder_a"]["feeder_name"], feeder_b_name=row["feeder_b"]["feeder_name"],
                side_a=row["side_a"], side_b=row["side_b"], state_evidence=evidence,
                catalog_operating_state=state, catalog_operating_basis=row["operating_basis"],
                display_eligible=row["display_eligible"], confirmed_identity=row["confirmed_identity"],
                effective_state=effective, state_view=state_view,
            )
            relations.append(relation)
            assessments.append(TieAssessment(
                equipment_key=switch, terminal_keys=(), sides=sides, operating_state=operating,
                classification=relation.classification,
                feeder_pair=(relation.feeder_a_id, relation.feeder_b_id),
                rationale=row["identity_basis"], terminal_room_id=row["room_id"],
            ))
        return TieRelationCatalog(
            feeders=tuple(payload["feeders"]), functional_relations=tuple(relations),
            assessments=tuple(assessments), source_path=source,
            source_status=payload["source_status"], source_schema_version=payload["schema_version"],
            run_id=payload["run_id"], snapshot_id=payload["snapshot_id"],
            state_view=state_view,
        )
    except KeyError as error:
        raise ValueError(f"feeder-tie catalog is missing required field: {error}") from error
