"""Data profiles, frozen requests and result bundles independent of Qt/renderer."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from os import PathLike
from pathlib import Path
import shutil
from uuid import UUID, uuid4

from .contracts import KINDS, SCHEMA_VERSION, validate_request
from .discovery import catalog_identity, discover_datasets
from .provider import load_provider, load_target_provider
from services.paths import resolve_path

from grid_runtime.paths import application_root

REPO_ROOT = application_root()
RESULT_ROOT = REPO_ROOT / "output" / "diagrams"


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"配置必须为 JSON 对象：{path}")
    return value


def _path(value, root: Path) -> str:
    if not value:
        return ""
    return str(resolve_path(str(value), root=root))


def _nested_parameter(values: dict, key: str):
    current = values
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _set_nested_parameter(values: dict, key: str, value) -> None:
    current = values
    parts = key.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            return
        current = child
    if parts and parts[-1] in current:
        current[parts[-1]] = value


def _resolve_parameter_paths(provider, kind: str, parameters: dict) -> dict:
    """Resolve schema-declared path inputs against the installed repository."""
    describe = getattr(provider, "describe", None)
    if not callable(describe):
        return parameters
    schema = describe()
    kinds = schema.get("kinds", []) if isinstance(schema, dict) else []
    descriptor = next((item for item in kinds if isinstance(item, dict) and item.get("id") == kind), None)
    if not descriptor:
        return parameters
    result = deepcopy(parameters)
    for field in descriptor.get("fields", []):
        if not isinstance(field, dict) or field.get("format") != "path" or not field.get("key"):
            continue
        key = str(field["key"])
        value = _nested_parameter(result, key)
        if isinstance(value, str) and value.strip():
            _set_nested_parameter(result, key, str(resolve_path(value, root=REPO_ROOT)))
    return result


def normalize_source(source: dict, *, repository_root: Path = REPO_ROOT) -> dict:
    """Normalize a supplied frozen source, never consult the active index here."""
    if not isinstance(source, dict):
        raise ValueError("数据版本配置无效")
    result = {key: str(source.get(key) or "") for key in
              ("id", "label", "run_id", "snapshot_id", "run_status")}
    for key in ("dataset_dir", "context_artifact", "feeder_tie_catalog", "index_path"):
        result[key] = _path(source.get(key), repository_root)
    if not result["dataset_dir"]:
        raise ValueError("请配置完整模型数据目录")
    result["label"] = result["label"] or result["snapshot_id"] or Path(result["dataset_dir"]).name
    result["run_id"] = result["run_id"] or Path(result["dataset_dir"]).name
    result["snapshot_id"] = result["snapshot_id"] or "working"
    result["run_status"] = result["run_status"] or "user_input"
    return result


def _availability(source: dict) -> tuple[dict, dict]:
    available = dict.fromkeys(KINDS, True)
    reasons = {}
    if not Path(source["dataset_dir"]).is_dir():
        return dict.fromkeys(KINDS, False), dict.fromkeys(KINDS, "模型目录不存在")
    if not source["run_id"] or not source["snapshot_id"]:
        return dict.fromkeys(KINDS, False), dict.fromkeys(KINDS, "请为数据版本填写运行编号和快照编号")
    if source["context_artifact"] and not Path(source["context_artifact"]).exists():
        return dict.fromkeys(KINDS, False), dict.fromkeys(KINDS, "模型上下文不存在")
    catalog = source["feeder_tie_catalog"]
    reason = ""
    if not catalog or not Path(catalog).is_file():
        reason = "该版本未配置可读的联络目录"
    elif not source["run_id"] or not source["snapshot_id"]:
        reason = "联络图需要配置运行编号和快照编号"
    else:
        try:
            value = catalog_identity(Path(catalog))
            if value.get("schema_name") != "gridsketch.feeder-ties":
                reason = "联络目录格式不受支持"
            elif value.get("run_id") != source["run_id"] or value.get("snapshot_id") != source["snapshot_id"]:
                reason = "联络目录与所选运行或快照不匹配"
        except (OSError, ValueError) as exc:
            reason = f"无法读取联络目录：{exc}"
    if reason:
        for kind in ("tie_relation", "station_total"):
            available[kind] = False
            reasons[kind] = reason
    return available, reasons


def list_datasets(profiles=None, *, repository_root=REPO_ROOT, scan_root=None, include_other_snapshots=False):
    from .discovery import load_project
    from grid_runtime.paths import resource_path
    root = resource_path('examples') if scan_root is None else resolve_path(str(scan_root), root=repository_root)
    candidates, errors = discover_datasets(root)
    candidates.extend(deepcopy(profiles or []))
    datasets, seen = [], set()
    for profile in candidates:
        try:
            if profile.get('index_path') and not profile.get('dataset_dir'):
                profile = load_project(resolve_path(profile['index_path'], root=repository_root))
            source = normalize_source(profile, repository_root=repository_root)
            key = source['dataset_dir'].casefold()
            if key in seen:
                continue
            source['available'], source['unavailable_reasons'] = _availability(source)
            datasets.append(source)
            seen.add(key)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
    return {'datasets': datasets, 'warnings': errors}


def _checked_source(source, kind):
    source = normalize_source(source)
    available, reasons = _availability(source)
    if not available[kind]:
        raise ValueError(reasons[kind])
    return source


def _write_json(path: Path, value: dict):
    # These files belong to a unique, service-created generation directory.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _with_generation_source(raw: bytes, manifest: dict) -> bytes:
    from lxml import etree
    root = etree.fromstring(raw, etree.XMLParser(resolve_entities=False, no_network=True))
    tag = "{urn:gridsketch-workbench:generation:1}source"
    provenance = root.find(".//" + tag)
    if provenance is None:
        namespace = etree.QName(root).namespace
        metadata = etree.SubElement(root, f"{{{namespace}}}metadata" if namespace else "metadata")
        provenance = etree.SubElement(metadata, tag, nsmap={"htg": "urn:gridsketch-workbench:generation:1"})
    provenance.attrib.update({"request-id": manifest["request_id"], "kind": manifest["kind"],
                              "run-id": manifest["source"]["run_id"],
                              "snapshot-id": manifest["source"]["snapshot_id"],
                              "manifest": manifest["manifest_path"],
                              "audit-scope": "original-generation-only"})
    return etree.tostring(root, encoding="utf-8", xml_declaration=True)


def handle_request(request: dict, *, progress=None, provider=None) -> dict:
    validate_request(request)
    request = deepcopy(request)
    identity = {"schema_version": SCHEMA_VERSION, "request_id": request["request_id"]}
    action = request["action"]
    if action == "datasets":
        return {**identity, **list_datasets(
            request.get("profiles"),
            scan_root=request.get("scan_root"),
            include_other_snapshots=request.get("include_other_snapshots", False),
        )}
    provider = provider or load_provider()
    if action == "describe":
        return {**provider.describe(), **identity}
    kind = request["kind"]
    source = _checked_source(request["source"], kind)
    if action == "targets":
        if kind == "supply_trace" and "query" in request:
            result = load_target_provider().query_targets(source, request["query"])
            return {**result, **identity, "source": source, "kind": kind}
        return {**identity, "source": source, "kind": kind,
                "targets": provider.list_targets(source, kind)}
    parameters = provider.resolve_parameters(kind, request.get("parameters", {}))
    parameters = _resolve_parameter_paths(provider, kind, parameters)
    directory = RESULT_ROOT / str(UUID(request["request_id"]))
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {**identity, "kind": kind, "source": source, "target": request["target"],
                "parameters": parameters, "provider": "model_renderer", "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(), "directory": str(directory),
                "manifest_path": str(directory / "manifest.json")}
    _write_json(directory / "request.json", {**request, "source": source, "parameters": parameters})
    _write_json(directory / "manifest.json", manifest)
    try:
        if progress:
            progress("数据版本已固定，开始生成接线图")
        result = provider.generate(kind, source, request["target"], parameters,
                                   directory, progress=progress)
        for key in ("svg_path", "json_path"):
            artifact = Path(result[key]).resolve()
            if not artifact.is_relative_to(directory) or not artifact.is_file():
                raise ValueError("生成器未返回本次任务目录内的有效结果文件")
            result[key] = str(artifact)
        manifest.update(result)
        manifest.update({**identity, "source": source, "parameters": parameters,
                         "directory": str(directory), "manifest_path": str(directory / "manifest.json"),
                         "status": "completed", "finished_at": datetime.now(timezone.utc).isoformat()})
        manifest.setdefault("warnings", [])
        manifest.setdefault("diagnostics", [])
        svg = Path(manifest["svg_path"])
        svg.write_bytes(_with_generation_source(svg.read_bytes(), manifest))
        _write_json(directory / "manifest.json", manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", error=str(exc), finished_at=datetime.now(timezone.utc).isoformat())
        _write_json(directory / "manifest.json", manifest)
        raise


def _result_directory(result):
    directory = Path(result["directory"]).resolve()
    if not directory.is_relative_to(RESULT_ROOT.resolve()) or directory == RESULT_ROOT.resolve():
        raise ValueError("请选择工作台生成记录")
    manifest = _read_json(directory / "manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("本次生成尚未完成，不能导出")
    return directory, manifest


def mark_cancelled(request_id: str) -> None:
    """Called after the worker exits, so no writer races with cancellation."""
    manifest_path = RESULT_ROOT / str(UUID(request_id)) / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if manifest.get("status") == "running":
            manifest.update(status="cancelled", finished_at=datetime.now(timezone.utc).isoformat())
            _write_json(manifest_path, manifest)


def _check_destination(target: Path, source: dict):
    from frontend.workbench.files import is_protected
    if is_protected(target):
        raise PermissionError("原始数据和生成记录只读，请选择其他工作目录")
    for key in ("dataset_dir", "context_artifact"):
        value = source.get(key)
        if value and (target == Path(value).resolve() or target.is_relative_to(Path(value).resolve())):
            raise PermissionError("不能向所选模型数据目录写入结果")


def export_bundle(result: dict, target_directory: Path) -> Path:
    """Copy a completed bundle to a fresh folder, retaining all audit artifacts."""
    directory, manifest = _result_directory(result)
    parent = Path(target_directory).expanduser().resolve()
    _check_destination(parent, manifest["source"])
    if not parent.is_dir():
        raise ValueError("请选择已有的导出目录")
    target = parent / f"{manifest['kind']}-{uuid4()}"
    shutil.copytree(directory, target)
    # Absolute artifact paths in the exported manifest should open exported files.
    def relocate(value):
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str) and value.startswith(str(directory)):
            try:
                return str(target / Path(value).relative_to(directory))
            except ValueError:
                pass
        return value
    exported = relocate(manifest)
    exported["original_generation_directory"] = str(directory)
    _write_json(target / "manifest.json", exported)
    return target


def create_edit_copy(result: dict, target_svg: Path) -> Path:
    """Use the same SVG version marker and atomic writer as layout/edit saves."""
    from frontend.workbench.files import atomic_write
    from frontend.workbench.svg_versions import saved_copy

    directory, manifest = _result_directory(result)
    target = Path(target_svg).expanduser().resolve()
    _check_destination(target, manifest["source"])
    if target.suffix.lower() != ".svg":
        raise ValueError("编辑副本请保存为 .svg 文件")
    source = Path(manifest["svg_path"]).resolve()
    if not source.is_relative_to(directory):
        raise ValueError("生成结果路径无效")
    raw = source.read_bytes()
    edited = saved_copy(_with_generation_source(raw, manifest), raw, source.name, "diagram.generate.copy")
    atomic_write(target, edited)
    return target
