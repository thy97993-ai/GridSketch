"""Data paths for working snapshots and finalized model_input result packages.

Legacy snapshots remain readable for the workbench and historical runs.
Logical snapshot identities never change when final data is promoted.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT_LAYOUT = "run-root-v2"
LEGACY_DATA_DIRS = {"sql": "sql形式数据集", "svg": "svg/配网svg"}
ROOT_DATA_DIRS = {kind: "整改后数据集/" + path for kind, path in LEGACY_DATA_DIRS.items()}
FINAL_WORKBOOK_NAME = "1-拓扑校验问题标准输出.xlsx"


def final_workbook_path(run_dir: str | Path) -> Path:
    root = Path(run_dir).resolve()
    current = root / FINAL_WORKBOOK_NAME
    if current.exists():
        return current
    # Historical runs remain readable; new publication uses FINAL_WORKBOOK_NAME.
    for legacy in (root / "拓扑校验问题标准输出.xlsx", root / "standard-output/standard-output.xlsx"):
        if legacy.exists():
            return legacy
    return current


def snapshot_data_dir(snapshot: str | Path, kind: str) -> Path:
    if kind not in ROOT_DATA_DIRS:
        raise ValueError(f"Unknown snapshot data kind: {kind}")
    snapshot = Path(snapshot).resolve()
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.is_file() else {}
    if manifest.get("data_layout") in {ROOT_LAYOUT, "run-root-v1"}:
        if snapshot.parent.name != "snapshots":
            raise ValueError("Root-layout snapshot must belong to a run's snapshots directory")
        directories = ROOT_DATA_DIRS if manifest.get("data_layout") == ROOT_LAYOUT else LEGACY_DATA_DIRS
        target = snapshot.parent.parent / directories[kind]
        # A publication interrupted between its two renames is still readable
        # and can be completed by the same publication operation.
        if target.is_dir():
            return target
        if manifest.get("data_layout") == ROOT_LAYOUT:
            legacy = snapshot.parent.parent / LEGACY_DATA_DIRS[kind]
            if legacy.is_dir():
                return legacy
    return snapshot / kind


def snapshot_resource_path(snapshot: str | Path, relative: str) -> Path:
    relative_path = Path(relative.replace("\\", "/"))
    if relative_path.is_absolute() or ".." in relative_path.parts or not relative_path.parts:
        raise ValueError("Resource outside snapshot")
    kind, *parts = relative_path.parts
    base = snapshot_data_dir(snapshot, kind) if kind in ROOT_DATA_DIRS else Path(snapshot).resolve()
    target = base.joinpath(*parts) if kind in ROOT_DATA_DIRS else base / relative_path
    target = target.resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError("Resource outside snapshot")
    return target
