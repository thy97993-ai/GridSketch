"""Repository-local active dataset index for downstream diagram development."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled

from grid_model import load_project_context, open_project_context


DEFAULT_INDEX_RELATIVE_PATH = Path("examples/demo/project.json")


@dataclass(frozen=True, slots=True)
class ActiveDatasetIndex:
    """Resolved read-only input selected for current downstream development."""

    index_path: Path
    repository_root: Path
    snapshot_root: Path
    sql_dir: Path
    svg_dir: Path | None
    feeder_tie_catalog: Path | None
    run_id: str
    snapshot_id: str
    run_status: str


@dataclass(frozen=True, slots=True)
class ResolvedDiagramInput:
    """One resolved input selection shared by every module-5.3 entrypoint."""

    context_artifact: Path | None
    dataset_dir: Path | None
    feeder_tie_catalog: Path | None
    active_index: ActiveDatasetIndex | None
    mode: str

    def metadata(self) -> dict[str, object]:
        """Return a compact, non-geographical source identity for outputs."""

        if self.active_index is not None:
            index = self.active_index
            result: dict[str, object] = {
                "mode": self.mode,
                "index_path": index.index_path.relative_to(
                    index.repository_root
                ).as_posix(),
                "run_id": index.run_id,
                "run_status": index.run_status,
                "snapshot_id": index.snapshot_id,
                "snapshot_root": index.snapshot_root.relative_to(
                    index.repository_root
                ).as_posix(),
                "sql_dir": index.sql_dir.relative_to(
                    index.repository_root
                ).as_posix(),
            }
            if self.feeder_tie_catalog is not None:
                result["feeder_tie_catalog"] = (
                    self.feeder_tie_catalog.relative_to(
                        index.repository_root
                    ).as_posix() if self.feeder_tie_catalog.is_relative_to(index.repository_root)
                    else str(self.feeder_tie_catalog)
                )
            return result
        result: dict[str, object] = {"mode": self.mode}
        if self.context_artifact is not None:
            result["context_artifact"] = str(self.context_artifact)
        if self.dataset_dir is not None:
            result["dataset_dir"] = str(self.dataset_dir)
        if self.feeder_tie_catalog is not None:
            result["feeder_tie_catalog"] = str(self.feeder_tie_catalog)
        return result


def _default_repository_root() -> Path:
    return application_root()


def _required_mapping(value: object, *, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"dataset index field {field!r} must be an object")
    return value


def _required_text(mapping: dict[str, object], field: str) -> str:
    value = mapping.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"dataset index field {field!r} must be non-empty text")
    return value.strip()


def _repository_path(repository_root: Path, value: str, *, field: str) -> Path:
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"dataset index field {field!r} must be repository-relative")
    return (repository_root / relative).resolve()


def load_active_dataset_index(
    *,
    repository_root: str | Path | None = None,
    index_path: str | Path | None = None,
) -> ActiveDatasetIndex | None:
    """Load the active downstream dataset, or return ``None`` when unconfigured."""

    root = (
        Path(repository_root).expanduser().resolve()
        if repository_root is not None
        else _default_repository_root()
    )
    path = (
        Path(index_path).expanduser().resolve()
        if index_path is not None
        else (root / DEFAULT_INDEX_RELATIVE_PATH).resolve()
    )
    if not path.is_file():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"active dataset index is unreadable: {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"unsupported active dataset index: {path}")

    root = path.parent
    selection = _required_mapping(payload.get("selection"), field="selection")
    paths = _required_mapping(payload.get("paths"), field="paths")
    snapshot_root = _repository_path(
        root,
        _required_text(paths, "snapshot_root"),
        field="snapshot_root",
    )
    sql_dir = _repository_path(
        root,
        _required_text(paths, "sql_dir"),
        field="sql_dir",
    )
    svg_dir = (
        _repository_path(
            root,
            _required_text(paths, "svg_dir"),
            field="svg_dir",
        )
        if "svg_dir" in paths
        else None
    )
    # Standalone single_line/supply_trace still use the SQL selection. The two tie
    # consumers require the catalog when they load it, not for every task.
    feeder_tie_catalog = (
        _repository_path(root, _required_text(paths, "feeder_tie_catalog"), field="feeder_tie_catalog")
        if "feeder_tie_catalog" in paths else None
    )
    if not snapshot_root.is_dir():
        raise FileNotFoundError(f"active snapshot directory does not exist: {snapshot_root}")
    if not sql_dir.is_dir():
        raise FileNotFoundError(f"active SQL dataset directory does not exist: {sql_dir}")
    return ActiveDatasetIndex(
        index_path=path,
        repository_root=root,
        snapshot_root=snapshot_root,
        sql_dir=sql_dir,
        svg_dir=svg_dir if svg_dir is not None and svg_dir.is_dir() else None,
        feeder_tie_catalog=feeder_tie_catalog,
        run_id=_required_text(selection, "run_id"),
        snapshot_id=_required_text(selection, "snapshot_id"),
        run_status=_required_text(selection, "run_status"),
    )


def resolve_diagram_input(
    *,
    context_artifact: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    feeder_tie_catalog: str | Path | None = None,
    repository_root: str | Path | None = None,
    index_path: str | Path | None = None,
) -> ResolvedDiagramInput:
    """Resolve one input contract for all module-5.3 generation workflows.

    Explicit paths remain temporary overrides.  When neither is supplied, the
    repository-local active dataset index is the sole default selector.
    """

    artifact = (
        Path(context_artifact).expanduser().resolve()
        if context_artifact is not None
        else None
    )
    dataset = (
        Path(dataset_dir).expanduser().resolve()
        if dataset_dir is not None
        else None
    )
    standard_output = (
        Path(feeder_tie_catalog).expanduser().resolve()
        if feeder_tie_catalog is not None
        else None
    )
    if artifact is not None or dataset is not None:
        mode = (
            "explicit_context_with_dataset_verification"
            if artifact is not None and dataset is not None
            else (
                "explicit_context_artifact"
                if artifact is not None
                else "explicit_dataset_dir"
            )
        )
        return ResolvedDiagramInput(
            context_artifact=artifact,
            dataset_dir=dataset,
            feeder_tie_catalog=standard_output,
            active_index=None,
            mode=mode,
        )

    active_index = load_active_dataset_index(
        repository_root=repository_root,
        index_path=index_path,
    )
    if active_index is None:
        if standard_output is not None:
            return ResolvedDiagramInput(None, None, standard_output, None,
                                        "explicit_feeder_tie_catalog")
        raise ValueError(
            "provide --context-artifact or --dataset-dir, or configure "
            "examples/demo/project.json"
        )
    return ResolvedDiagramInput(
        context_artifact=None,
        dataset_dir=active_index.sql_dir,
        feeder_tie_catalog=standard_output or active_index.feeder_tie_catalog,
        active_index=active_index,
        mode=("active_dataset_index_with_catalog_override" if standard_output is not None
              else "active_dataset_index"),
    )


def load_diagram_context(resolved_input: ResolvedDiagramInput):
    """Load ProjectContext through the already resolved shared input contract."""

    if resolved_input.context_artifact is not None:
        return open_project_context(
            resolved_input.context_artifact,
            dataset_dir=resolved_input.dataset_dir,
            verify_dataset=resolved_input.dataset_dir is not None,
        )
    if resolved_input.dataset_dir is None:
        raise ValueError("resolved diagram input has no readable data source")
    return load_project_context(resolved_input.dataset_dir)


__all__ = [
    "ActiveDatasetIndex",
    "DEFAULT_INDEX_RELATIVE_PATH",
    "ResolvedDiagramInput",
    "load_active_dataset_index",
    "load_diagram_context",
    "resolve_diagram_input",
]
