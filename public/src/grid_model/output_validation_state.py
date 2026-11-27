"""Read a prepared output's validation status without running its validator.

File dates and sizes are freshness observations only, never evidence of business
correctness.  Only the workflow's actual validator may publish a passed result.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .snapshot_paths import snapshot_data_dir


STATE_NAME = "machine-validation-state.json"
SCHEMA_VERSION = "1.0"


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("状态或运行元数据必须是对象")
    return value


def _resolve(root: Path, value: str, recorded_root: Path | None = None) -> Path:
    path = Path(value)
    if recorded_root is not None and path.is_absolute() and path.is_relative_to(recorded_root):
        path = root / path.relative_to(recorded_root)
    return (path if path.is_absolute() else root / path).resolve()


def capture_prepared_inputs(run_dir: str | Path, *, recorded_root: Path | None = None) -> dict[str, Any]:
    """Observe the prepared files, accepted resources and recorded provenance."""
    root = Path(run_dir).resolve()
    run = _read(root / "run.json")
    resolve = lambda value: _resolve(root, value, recorded_root)
    output = root / "standard-output"
    required = {output / "collected.json", output / "machine-standard-output-review.xlsx"}
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"正式输出尚未准备：{path.name}")
    paths = set(required)
    accepted = run.get("accepted_snapshot")
    if accepted:
        snapshot = resolve(accepted)
        if not snapshot.is_dir():
            raise FileNotFoundError("当前接纳快照不可用")
        paths.update(path for path in snapshot.rglob("*") if path.is_file())
        for kind in ("sql", "svg"):
            resource = snapshot_data_dir(snapshot, kind)
            paths.add(resource)
            paths.update(path for path in resource.rglob("*") if path.is_file())
    # Only metadata consumed by collection/review, not arbitrary result files.
    source_names = {"round.json", "applied_repairs.jsonl", "standard-output-fragment.json"}
    rounds = root / "rounds"
    if rounds.is_dir():
        paths.update(path for path in rounds.rglob("*") if path.name in source_names and path.is_file())
    final_dirs = run.get("final_assessment_dirs") or {}
    if not isinstance(final_dirs, dict):
        raise ValueError("最终分析目录记录无效")
    for directory in final_dirs.values():
        paths.add(resolve(directory) / "standard-output-fragment.json")
    scoring = run.get("module_5") or {}
    if not isinstance(scoring, dict):
        raise ValueError("结果来源记录无效")
    paths.add(root / "scoring" / "standard-output-fragment.json")
    if scoring.get("output_dir"):
        paths.add(resolve(scoring["output_dir"]) / "standard-output-fragment.json")
    for item in run.get("round_record_index") or []:
        if isinstance(item, dict) and item.get("round_record"):
            paths.add(resolve(item["round_record"]))
    observations = {}
    for path in sorted(paths, key=str):
        try:
            stat = path.stat()
            observations[str(path.resolve())] = {"size": stat.st_size, "modified_ns": stat.st_mtime_ns}
        except FileNotFoundError:
            observations[str(path.resolve())] = None
    return {"run_dir": str(root), "run_id": run.get("run_id", root.name),
            "accepted_snapshot": str(resolve(accepted)) if accepted else None,
            "final_assessment_dirs": final_dirs, "round_record_index": run.get("round_record_index"),
            "scoring_output_dir": scoring.get("output_dir"), "files": observations}


def write_machine_validation(run_dir: str | Path, state: dict) -> Path:
    """Workflow-owned state only; never edit a workbook, collection or run.json."""
    target = Path(run_dir).resolve() / "standard-output" / STATE_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                     prefix=".machine-validation-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(state, stream, ensure_ascii=False, indent=2)
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def validation_attempt_is_current(run_dir: str | Path, attempt_id: str) -> bool:
    try:
        return _read(Path(run_dir) / "standard-output" / STATE_NAME).get("attempt_id") == attempt_id
    except (OSError, ValueError, TypeError):
        return False


def _process_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def read_machine_validation(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    path = root / "standard-output" / STATE_NAME
    if not path.is_file():
        return {"status": "not_run", "reason": "当前正式输出尚无独立机器校验记录。"}
    try:
        state = _read(path)
        status = state.get("status")
        if (state.get("schema_version") != SCHEMA_VERSION
                or state.get("scope") != "prepared_standard_output"
                or status not in {"running", "passed", "failed", "stale", "interrupted"}):
            raise ValueError("机器校验记录格式无效")
        result = {key: state[key] for key in (
            "status", "defect_count", "checked_at_utc", "started_at_utc", "reason", "accepted_snapshot"
        ) if key in state}
        recorded_root = Path(state.get("run_dir") or "")
        inputs = state.get("inputs")
        if state.get("run_dir") != str(root):
            run = _read(root / "run.json")
            if (not recorded_root.is_absolute() or recorded_root.name != root.name
                    or not isinstance(inputs, dict) or inputs.get("run_id") != root.name
                    or run.get("run_id") != root.name):
                return {**result, "status": "stale", "reason": "记录不属于当前运行目录，需重新校验。"}
            # A whole-run relocation changes access paths, not provenance or the
            # recorded business verdict. Prefer the packaged files even when
            # the original developer directory still exists.
            inputs = dict(inputs)
            inputs["run_dir"] = str(root)
            if inputs.get("accepted_snapshot"):
                inputs["accepted_snapshot"] = str(_resolve(root, inputs["accepted_snapshot"], recorded_root))
            inputs["files"] = {str(_resolve(root, name, recorded_root)): value
                               for name, value in inputs["files"].items()}
            if result.get("accepted_snapshot"):
                result["accepted_snapshot"] = str(_resolve(root, result["accepted_snapshot"], recorded_root))
        if status == "passed" and (
            state.get("output_validation") != "passed" or state.get("validation_lifecycle") != "complete"
            or type(state.get("defect_count")) is not int or state["defect_count"] != 0
        ):
            raise ValueError("通过状态与实际校验结果不一致")
        try:
            current = capture_prepared_inputs(root, recorded_root=recorded_root)
        except (OSError, ValueError, TypeError):
            current = None
        if current != inputs or (current is None and status == "passed"):
            return {**result, "status": "stale", "reason": "正式输出或来源已变化，需重新校验。"}
        if status == "running" and not _process_alive(state.get("process_id")):
            return {**result, "status": "interrupted", "reason": "上次校验进程已结束，尚无完成结果。"}
        final = state.get("final_workbook")
        result["final_workbook_verified"] = False
        if final is not None:
            from .snapshot_paths import final_workbook_path
            final_path = final_workbook_path(root)
            stat = final_path.stat() if final_path.is_file() else None
            if (str(_resolve(root, final.get("path") or "", recorded_root)) != str(final_path) or stat is None
                    or final.get("size") != stat.st_size or final.get("modified_ns") != stat.st_mtime_ns):
                return {**result, "status": "stale", "reason": "最终定稿文件已变化或缺失，需重新校验定稿。"}
            result["final_workbook_verified"] = status == "passed"
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return {"status": "unavailable", "reason": "机器校验状态不可读取或不完整，请重新校验。"}
