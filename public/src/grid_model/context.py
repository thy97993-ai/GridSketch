"""Unified, immutable entry point for one verified SQL dataset state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ._version import __version__
from .canonical import (
    PREPROCESSING_VERSION,
    CanonicalTables,
    CanonicalizationReport,
    CanonicalizationResult,
    load_canonical_tables,
)
from .catalog import (
    CatalogBuildReport,
    CatalogBuildResult,
    GridCatalog,
    build_grid_catalog,
)
from .errors import ProjectContextNotReadyError
from .models import (
    DatasetManifest,
    InspectionResult,
    JsonModel,
    ObservedSchema,
    SchemaRegistry,
    ValidationReport,
)
from .raw import RawLoadReport, RawLoadResult, RawTables
from .relations import (
    RelationBuildReport,
    RelationBuildResult,
    RelationIndex,
    build_relation_index,
)


CONTEXT_VERSION = "2"


@dataclass(frozen=True)
class ProjectMetadata(JsonModel):
    """Identity and reproducibility metadata for one ProjectContext."""

    context_version: str
    public_api_version: str
    preprocessing_version: str
    dataset_root: str
    dataset_fingerprint: str
    contract_version: str
    manifest_generated_at_utc: str
    source_file_count: int
    table_count: int
    source_row_count: int
    row_count: int
    source_hashes_verified: bool


@dataclass(frozen=True)
class ProjectReports(JsonModel):
    """All stage reports, kept separate to avoid double-counting issues."""

    inspection: ValidationReport
    raw_load: RawLoadReport
    canonicalization: CanonicalizationReport
    catalog: CatalogBuildReport
    relations: RelationBuildReport

    @property
    def can_proceed(self) -> bool:
        return all(
            report.can_proceed
            for report in (
                self.inspection,
                self.raw_load,
                self.canonicalization,
                self.catalog,
                self.relations,
            )
        )

    @property
    def blocking_stages(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, report in (
                ("inspection", self.inspection),
                ("raw_load", self.raw_load),
                ("canonicalization", self.canonicalization),
                ("catalog", self.catalog),
                ("relations", self.relations),
            )
            if not report.can_proceed
        )


@dataclass(frozen=True, eq=False)
class ProjectContext:
    """Read-only facade over one internally consistent public-data build chain."""

    metadata: ProjectMetadata
    raw_result: RawLoadResult = field(repr=False)
    canonical_result: CanonicalizationResult = field(repr=False)
    catalog_result: CatalogBuildResult = field(repr=False)
    relation_result: RelationBuildResult = field(repr=False)

    def __post_init__(self) -> None:
        self.validate_consistency()

    def validate_consistency(self) -> None:
        """Recheck the full object graph, including after snapshot restoration."""
        if self.canonical_result.raw_load_result is not self.raw_result:
            raise ValueError("canonical result must originate from the context raw result")
        if self.catalog_result.canonical_result is not self.canonical_result:
            raise ValueError("catalog result must originate from the context canonical result")
        if self.relation_result.canonical_result is not self.canonical_result:
            raise ValueError("relation result must originate from the context canonical result")
        if self.relation_result.catalog_result is not self.catalog_result:
            raise ValueError("relation result must originate from the context catalog result")
        if self.relation_result.relations.catalog is not self.catalog_result.catalog:
            raise ValueError("relation index and context catalog must share one identity")

        manifest = self.raw_result.manifest
        fingerprint = manifest.dataset_fingerprint
        fingerprints = (
            self.metadata.dataset_fingerprint,
            self.catalog_result.catalog.dataset_fingerprint,
            self.catalog_result.report.dataset_fingerprint,
            self.relation_result.report.dataset_fingerprint,
        )
        if any(value != fingerprint for value in fingerprints):
            raise ValueError("ProjectContext components have different dataset fingerprints")

        contract_version = self.raw_result.schema_registry.contract_version
        if self.canonical_result.tables.schema_registry != self.raw_result.schema_registry:
            raise ValueError("raw and canonical tables use different schema registries")
        if self.catalog_result.catalog.contract_version != contract_version:
            raise ValueError("catalog and tables use different contract versions")
        if self.metadata.contract_version != contract_version:
            raise ValueError("metadata and tables use different contract versions")

        raw_rows = self.raw_result.tables.total_row_count
        canonical_rows = self.canonical_result.tables.total_row_count
        if self.metadata.source_row_count != raw_rows:
            raise ValueError("ProjectContext metadata has a different source row count")
        if self.metadata.row_count != canonical_rows:
            raise ValueError("ProjectContext components have different row counts")
        if self.metadata.preprocessing_version != PREPROCESSING_VERSION:
            raise ValueError("ProjectContext preprocessing version is stale")
        canonical_report = self.canonical_result.report
        if (
            canonical_report.input_row_count != raw_rows
            or canonical_report.output_row_count != canonical_rows
            or raw_rows - canonical_rows
            != canonical_report.deduplicated_row_count
        ):
            raise ValueError(
                "ProjectContext preprocessing report does not reconcile row counts"
            )
        if self.metadata.dataset_root != manifest.dataset_root:
            raise ValueError("metadata and manifest use different dataset roots")
        if self.metadata.source_file_count != manifest.file_count:
            raise ValueError("metadata and manifest have different source file counts")
        if self.metadata.table_count != len(self.canonical_result.tables.tables):
            raise ValueError("metadata and canonical tables have different table counts")

    @property
    def manifest(self) -> DatasetManifest:
        return self.raw_result.manifest

    @property
    def schema_registry(self) -> SchemaRegistry:
        return self.raw_result.schema_registry

    @property
    def observed_schema(self) -> ObservedSchema:
        return self.raw_result.observed_schema

    @property
    def inspection_result(self) -> InspectionResult:
        return InspectionResult(
            manifest=self.manifest,
            schema_registry=self.schema_registry,
            observed_schema=self.observed_schema,
            report=self.raw_result.inspection_report,
        )

    @property
    def raw_tables(self) -> RawTables:
        """Lossless parsed rows for auditing; business modules normally use tables."""
        return self.raw_result.tables

    @property
    def tables(self) -> CanonicalTables:
        return self.canonical_result.tables

    @property
    def catalog(self) -> GridCatalog:
        return self.catalog_result.catalog

    @property
    def relations(self) -> RelationIndex:
        return self.relation_result.relations

    @property
    def reports(self) -> ProjectReports:
        return ProjectReports(
            inspection=self.raw_result.inspection_report,
            raw_load=self.raw_result.report,
            canonicalization=self.canonical_result.report,
            catalog=self.catalog_result.report,
            relations=self.relation_result.report,
        )

    @property
    def dataset_fingerprint(self) -> str:
        return self.metadata.dataset_fingerprint

    @property
    def contract_version(self) -> str:
        return self.metadata.contract_version

    @property
    def public_api_version(self) -> str:
        return self.metadata.public_api_version

    @property
    def can_proceed(self) -> bool:
        return self.reports.can_proceed

    @property
    def blocking_stages(self) -> tuple[str, ...]:
        return self.reports.blocking_stages

    def assert_ready(self) -> None:
        """Raise one stable context-level error when any build stage is blocked."""
        if not self.can_proceed:
            raise ProjectContextNotReadyError(self)


def _assemble_project_context(
    canonical_result: CanonicalizationResult,
    catalog_result: CatalogBuildResult,
    relation_result: RelationBuildResult,
) -> ProjectContext:
    raw_result = canonical_result.raw_load_result
    if raw_result is None:
        raise ValueError(
            "ProjectContext requires CanonicalTables produced from a verified "
            "RawLoadResult"
        )
    manifest = raw_result.manifest
    metadata = ProjectMetadata(
        context_version=CONTEXT_VERSION,
        public_api_version=__version__,
        preprocessing_version=PREPROCESSING_VERSION,
        dataset_root=manifest.dataset_root,
        dataset_fingerprint=manifest.dataset_fingerprint,
        contract_version=raw_result.schema_registry.contract_version,
        manifest_generated_at_utc=manifest.generated_at_utc,
        source_file_count=manifest.file_count,
        table_count=len(canonical_result.tables.tables),
        source_row_count=raw_result.tables.total_row_count,
        row_count=canonical_result.tables.total_row_count,
        source_hashes_verified=raw_result.report.source_hashes_verified,
    )
    return ProjectContext(
        metadata=metadata,
        raw_result=raw_result,
        canonical_result=canonical_result,
        catalog_result=catalog_result,
        relation_result=relation_result,
    )


def build_project_context(
    canonical_result: CanonicalizationResult,
    *,
    strict: bool = True,
    max_issue_samples: int = 1000,
) -> ProjectContext:
    """Build Catalog and RelationIndex once around verified canonical tables."""
    if canonical_result.raw_load_result is None:
        raise ValueError(
            "build_project_context requires a CanonicalizationResult returned by "
            "load_canonical_tables or canonicalize_tables(RawLoadResult)"
        )
    catalog_result = build_grid_catalog(
        canonical_result,
        strict=strict,
        max_issue_samples=max_issue_samples,
    )
    relation_result = build_relation_index(
        canonical_result,
        catalog_result,
        strict=strict,
        max_issue_samples=max_issue_samples,
    )
    context = _assemble_project_context(
        canonical_result,
        catalog_result,
        relation_result,
    )
    if strict:
        context.assert_ready()
    return context


def load_project_context(
    dataset_dir: str | Path,
    *,
    contract_path: str | Path | None = None,
    strict: bool = True,
    verify_source_hashes: bool = False,
    max_issue_samples: int = 1000,
) -> ProjectContext:
    """Load SQL once and return the unified read-only project entry point."""
    canonical_result = load_canonical_tables(
        dataset_dir,
        contract_path=contract_path,
        strict=strict,
        verify_source_hashes=verify_source_hashes,
        max_issue_samples=max_issue_samples,
    )
    return build_project_context(
        canonical_result,
        strict=strict,
        max_issue_samples=max_issue_samples,
    )
