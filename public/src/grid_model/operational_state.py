"""Read accepted snapshot actions without changing observed switch states."""
from copy import deepcopy
import json
from pathlib import Path


def read_accepted_operational_states(snapshot: Path, *, snapshot_id: str) -> dict:
    snapshot = Path(snapshot)
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("snapshot_id") != snapshot_id:
        raise ValueError("operational state snapshot_id mismatch")
    payload = json.loads((snapshot / "operational_state.json").read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0.0" or not isinstance(payload.get("switch_states"), dict):
        raise ValueError("invalid operational state file")
    accepted = set(manifest.get("applied_operational_action_ids", ()))
    states = payload["switch_states"]
    for switch_id, record in states.items():
        if (not switch_id or not isinstance(record, dict)
                or record.get("state") != "open" or not record.get("plan_id")
                or not record.get("action_id") or record["action_id"] not in accepted):
            raise ValueError(f"unaccepted or invalid operational action: {switch_id}")
    return states


def project_catalog_effective_states(payload: dict, states: dict, *, run_id: str,
                                     snapshot_id: str) -> dict:
    """Add a state layer; relation identities and model classification stay intact."""
    if payload.get("snapshot_id") != snapshot_id:
        raise ValueError("catalog snapshot_id mismatch")
    result = deepcopy(payload)
    result.update(schema_version="1.1.0", run_id=run_id, snapshot_id=snapshot_id,
                  state_scope="post_rectification_effective_state")
    for row in result["relations"]:
        action = states.get(row["switch_id"])
        row["effective_state"] = {
            "state": "open" if action else row["operating_state"],
            "basis": "applied_operational_rectification" if action else row["operating_basis"],
            "overridden": bool(action),
            "action_id": action["action_id"] if action else None,
            "plan_id": action["plan_id"] if action else None,
            "run_id": run_id, "snapshot_id": snapshot_id,
        }
    return result
