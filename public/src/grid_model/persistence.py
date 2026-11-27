"""Trusted, versioned persistence for fast ProjectContext restoration."""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._version import __version__
from .canonical import PREPROCESSING_VERSION
from .context import CONTEXT_VERSION, ProjectContext, load_project_context
from .errors import ContextArtifactError, ContextArtifactStaleError
from .models import JsonModel


ARTIFACT_FORMAT_VERSION = "2"
ARTIFACT_MANIFEST_NAME = "artifact_manifest.json"
ARTIFACT_PAYLOAD_NAME = "project_context.pkl"


@dataclass(frozen=True)
class ContextSourceFile(JsonModel):
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ContextArtifactMetadata(JsonModel):
    artifact_format_version: str
    public_api_version: str
    context_version: str
    preprocessing_version: str
    created_at_utc: str
    dataset_root: str
    dataset_fingerprint: str
    contract_version: str
    source_files: tuple[ContextSourceFile, ...]
    payload_file: str
    payload_size_bytes: int
    payload_sha256: str
    source_row_count: int
    row_count: int
    entity_count: int
    entity_edge_count: int
    record_edge_count: int


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _metadata_from_dict(payload: Any) -> ContextArtifactMetadata:
    if not isinstance(payload, dict):
        raise ContextArtifactError("context artifact manifest must be a JSON object")
    try:
        source_files = tuple(
            ContextSourceFile(
                relative_path=str(item["relative_path"]),
                size_bytes=int(item["size_bytes"]),
                sha256=str(item["sha256"]),
            )
            for item in payload["source_files"]
        )
        return ContextArtifactMetadata(
            artifact_format_version=str(payload["artifact_format_version"]),
            public_api_version=str(payload["public_api_version"]),
            context_version=str(payload["context_version"]),
            preprocessing_version=str(payload.get("preprocessing_version", "0")),
            created_at_utc=str(payload["created_at_utc"]),
            dataset_root=str(payload["dataset_root"]),
            dataset_fingerprint=str(payload["dataset_fingerprint"]),
            contract_version=str(payload["contract_version"]),
            source_files=source_files,
            payload_file=str(payload["payload_file"]),
            payload_size_bytes=int(payload["payload_size_bytes"]),
            payload_sha256=str(payload["payload_sha256"]),
            source_row_count=int(
                payload.get("source_row_count", payload["row_count"])
            ),
            row_count=int(payload["row_count"]),
            entity_count=int(payload["entity_count"]),
            entity_edge_count=int(payload["entity_edge_count"]),
            record_edge_count=int(payload["record_edge_count"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ContextArtifactError(
            f"invalid context artifact manifest: {error}"
        ) from error


def read_context_artifact_metadata(
    artifact_dir: str | Path,
) -> ContextArtifactMetadata:
    manifest_path = Path(artifact_dir).resolve() / ARTIFACT_MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"context artifact manifest not found: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContextArtifactError(
            f"cannot read context artifact manifest: {manifest_path}"
        ) from error
    return _metadata_from_dict(payload)


def _validate_metadata(metadata: ContextArtifactMetadata) -> None:
    if metadata.artifact_format_version != ARTIFACT_FORMAT_VERSION:
        raise ContextArtifactStaleError(
            "context artifact format changed: "
            f"{metadata.artifact_format_version} != {ARTIFACT_FORMAT_VERSION}"
        )
    if metadata.context_version != CONTEXT_VERSION:
        raise ContextArtifactStaleError(
            f"context version changed: {metadata.context_version} != {CONTEXT_VERSION}"
        )
    if metadata.public_api_version != __version__:
        raise ContextArtifactStaleError(
            "public API version changed: "
            f"{metadata.public_api_version} != {__version__}"
        )
    if metadata.preprocessing_version != PREPROCESSING_VERSION:
        raise ContextArtifactStaleError(
            "context preprocessing version changed: "
            f"{metadata.preprocessing_version} != {PREPROCESSING_VERSION}"
        )
    if Path(metadata.payload_file).name != metadata.payload_file:
        raise ContextArtifactError("context payload filename must not contain a path")
    if metadata.payload_file != ARTIFACT_PAYLOAD_NAME:
        raise ContextArtifactStaleError(
            f"unexpected context payload name: {metadata.payload_file}"
        )
def _validate_dataset_files(
    metadata: ContextArtifactMetadata,
    dataset_dir: Path,
) -> None:
    if not dataset_dir.is_dir():
        raise ContextArtifactStaleError(
            f"dataset directory does not exist: {dataset_dir}"
        )
    for expected in metadata.source_files:
        path = (dataset_dir / Path(expected.relative_path)).resolve()
        try:
            path.relative_to(dataset_dir.resolve())
        except ValueError as error:
            raise ContextArtifactError(
                f"SQL source path escapes dataset directory: {expected.relative_path}"
            ) from error
        if not path.is_file():
            raise ContextArtifactStaleError(
                f"SQL source file does not exist: {expected.relative_path}"
            )


def save_project_context(
    context: ProjectContext,
    artifact_dir: str | Path,
) -> ContextArtifactMetadata:
    """Atomically save one trusted context payload plus a machine-readable manifest."""
    context.validate_consistency()
    context.assert_ready()
    output = Path(artifact_dir).resolve()
    dataset_root = Path(context.manifest.dataset_root).resolve()
    if _is_within(output, dataset_root):
        raise ValueError("context artifact directory must not be inside the dataset")
    output.mkdir(parents=True, exist_ok=True)

    payload_path = output / ARTIFACT_PAYLOAD_NAME
    payload_temp = output / f".{ARTIFACT_PAYLOAD_NAME}.{os.getpid()}.tmp"
    manifest_path = output / ARTIFACT_MANIFEST_NAME
    manifest_temp = output / f".{ARTIFACT_MANIFEST_NAME}.{os.getpid()}.tmp"
    try:
        with payload_temp.open("wb") as stream:
            pickle.dump(context, stream, protocol=5)
            stream.flush()
            os.fsync(stream.fileno())
        payload_size = payload_temp.stat().st_size
        os.replace(payload_temp, payload_path)

        source_files = tuple(
            ContextSourceFile(item.relative_path, item.size_bytes, item.sha256)
            for item in context.manifest.files
        )
        metadata = ContextArtifactMetadata(
            artifact_format_version=ARTIFACT_FORMAT_VERSION,
            public_api_version=__version__,
            context_version=CONTEXT_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_root=context.manifest.dataset_root,
            dataset_fingerprint=context.dataset_fingerprint,
            contract_version=context.contract_version,
            source_files=source_files,
            payload_file=ARTIFACT_PAYLOAD_NAME,
            payload_size_bytes=payload_size,
            # Legacy field retained for old manifests; it is not a content
            # proof and is not checked during restore.
            payload_sha256="",
            source_row_count=context.raw_tables.total_row_count,
            row_count=context.tables.total_row_count,
            entity_count=context.catalog.total_entity_count,
            entity_edge_count=context.relation_result.report.entity_edge_count,
            record_edge_count=context.relation_result.report.record_edge_count,
        )
        manifest_temp.write_text(
            metadata.to_json(indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(manifest_temp, manifest_path)
        return metadata
    finally:
        payload_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)


def open_project_context(
    artifact_dir: str | Path,
    *,
    dataset_dir: str | Path | None = None,
    verify_dataset: bool = True,
    strict: bool = True,
) -> ProjectContext:
    """Restore a trusted context snapshot without reparsing SQL statements."""
    output = Path(artifact_dir).resolve()
    metadata = read_context_artifact_metadata(output)
    _validate_metadata(metadata)
    payload_path = output / metadata.payload_file
    if not payload_path.is_file():
        raise ContextArtifactError(f"context payload not found: {payload_path}")
    if verify_dataset:
        source_root = (
            Path(dataset_dir).resolve()
            if dataset_dir is not None
            else Path(metadata.dataset_root).resolve()
        )
        _validate_dataset_files(metadata, source_root)

    try:
        with payload_path.open("rb") as stream:
            context = pickle.load(stream)
    except (OSError, pickle.PickleError, AttributeError, EOFError) as error:
        raise ContextArtifactError("cannot restore context payload") from error
    if not isinstance(context, ProjectContext):
        raise ContextArtifactError("context payload contains an unexpected object type")
    try:
        context.validate_consistency()
    except ValueError as error:
        raise ContextArtifactError(
            f"restored context failed consistency checks: {error}"
        ) from error
    if context.contract_version != metadata.contract_version:
        raise ContextArtifactError("restored context and artifact contract differ")
    if context.public_api_version != metadata.public_api_version:
        raise ContextArtifactStaleError(
            "restored context was created by a different public API version"
        )
    if context.tables.total_row_count != metadata.row_count:
        raise ContextArtifactError("restored context row count differs from manifest")
    if context.raw_tables.total_row_count != metadata.source_row_count:
        raise ContextArtifactError(
            "restored context source row count differs from manifest"
        )
    if context.catalog.total_entity_count != metadata.entity_count:
        raise ContextArtifactError("restored context entity count differs from manifest")
    if strict:
        context.assert_ready()
    return context


def load_or_build_project_context(
    dataset_dir: str | Path,
    artifact_dir: str | Path,
    *,
    contract_path: str | Path | None = None,
    strict: bool = True,
    verify_source_hashes: bool = False,
    max_issue_samples: int = 1000,
    rebuild_if_stale: bool = True,
) -> ProjectContext:
    """Open a valid artifact, or rebuild it once from SQL when missing/stale."""
    try:
        return open_project_context(
            artifact_dir,
            dataset_dir=dataset_dir,
            verify_dataset=True,
            strict=strict,
        )
    except (FileNotFoundError, ContextArtifactError):
        if not rebuild_if_stale:
            raise
    context = load_project_context(
        dataset_dir,
        contract_path=contract_path,
        strict=strict,
        verify_source_hashes=verify_source_hashes,
        max_issue_samples=max_issue_samples,
    )
    save_project_context(context, artifact_dir)
    return context
