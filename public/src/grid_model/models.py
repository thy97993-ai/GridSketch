"""Immutable public models and stable JSON serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


def to_primitive(value: Any) -> Any:
    """Convert public models into JSON-compatible values without losing order."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if is_dataclass(value):
        return {field.name: to_primitive(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): to_primitive(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_primitive(item) for item in value]
    return value


class JsonModel:
    def to_dict(self) -> dict[str, Any]:
        return to_primitive(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, indent=indent, sort_keys=False
        )


@dataclass(frozen=True)
class ReferenceTarget(JsonModel):
    table: str
    column: str


@dataclass(frozen=True)
class ReferenceRule(JsonModel):
    targets: tuple[ReferenceTarget, ...]
    strength: str = "soft"
    source: str = "semantic_contract"
    description: str | None = None


@dataclass(frozen=True)
class ColumnContract(JsonModel):
    name: str
    ordinal: int
    sql_type: str
    nullable: bool
    logical_type: str
    role: str
    required: bool = True
    description: str | None = None
    references: tuple[ReferenceRule, ...] = ()


@dataclass(frozen=True)
class KeyContract(JsonModel):
    name: str
    columns: tuple[str, ...]
    kind: str
    source: str
    validate_uniqueness: bool = True


@dataclass(frozen=True)
class DynamicColumnRule(JsonModel):
    pattern: str
    logical_type: str
    role: str
    min_count: int = 0
    replaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableContract(JsonModel):
    schema_name: str
    name: str
    description: str | None
    columns: tuple[ColumnContract, ...]
    keys: tuple[KeyContract, ...] = ()
    dynamic_columns: tuple[DynamicColumnRule, ...] = ()

    def column(self, name: str) -> ColumnContract | None:
        wanted = name.upper()
        return next((column for column in self.columns if column.name == wanted), None)


@dataclass(frozen=True)
class SchemaRegistry(JsonModel):
    contract_version: str
    schema_name: str
    tables: tuple[TableContract, ...]

    def table(self, name: str) -> TableContract | None:
        wanted = name.upper()
        return next((table for table in self.tables if table.name == wanted), None)


@dataclass(frozen=True)
class ObservedColumn(JsonModel):
    name: str
    ordinal: int
    sql_type: str
    nullable: bool
    comment: str | None = None


@dataclass(frozen=True)
class ObservedTable(JsonModel):
    schema_name: str
    name: str
    columns: tuple[ObservedColumn, ...]
    declared_primary_key: tuple[str, ...] = ()
    comment: str | None = None
    source_file: str | None = None
    source_line: int | None = None

    def column(self, name: str) -> ObservedColumn | None:
        wanted = name.upper()
        return next((column for column in self.columns if column.name == wanted), None)


@dataclass(frozen=True)
class ObservedSchema(JsonModel):
    schema_name: str
    tables: tuple[ObservedTable, ...]

    def table(self, name: str) -> ObservedTable | None:
        wanted = name.upper()
        return next((table for table in self.tables if table.name == wanted), None)


@dataclass(frozen=True)
class FileManifest(JsonModel):
    relative_path: str
    role: str
    size_bytes: int
    sha256: str
    encoding: str
    statement_count: int
    create_table_count: int
    insert_count: int
    parsed_insert_count: int
    failed_insert_count: int
    parse_error_count: int
    tables: tuple[str, ...]
    column_signature_count: int


@dataclass(frozen=True)
class TableRowCount(JsonModel):
    table_name: str
    row_count: int


@dataclass(frozen=True)
class DatasetManifest(JsonModel):
    manifest_version: str
    contract_version: str
    generated_at_utc: str
    dataset_root: str
    dataset_fingerprint: str
    file_count: int
    schema_file_count: int
    data_file_count: int
    table_count: int
    total_insert_count: int
    parsed_row_count: int
    failed_insert_count: int
    total_size_bytes: int
    files: tuple[FileManifest, ...]
    table_row_counts: tuple[TableRowCount, ...]


@dataclass(frozen=True)
class ValidationIssue(JsonModel):
    issue_code: str
    severity: Severity
    message: str
    source_file: str | None = None
    source_line: int | None = None
    table_name: str | None = None
    record_id: str | None = None
    field_name: str | None = None
    raw_value: str | None = None


@dataclass(frozen=True)
class CountByName(JsonModel):
    name: str
    count: int


@dataclass(frozen=True)
class KeyStat(JsonModel):
    key_name: str
    null_row_count: int
    duplicate_row_count: int
    duplicate_value_count: int


@dataclass(frozen=True)
class ReferenceStat(JsonModel):
    source_table: str
    source_column: str
    targets: tuple[ReferenceTarget, ...]
    total_row_count: int
    null_row_count: int
    non_null_row_count: int
    matched_row_count: int
    orphan_row_count: int
    orphan_value_count: int
    coverage: float | None
    orphan_value_samples: tuple[str, ...]


@dataclass(frozen=True)
class TableInspectionStat(JsonModel):
    table_name: str
    insert_count: int
    parsed_row_count: int
    failed_row_count: int
    full_row_duplicate_count: int
    column_signatures: tuple[tuple[str, ...], ...]
    null_counts: tuple[CountByName, ...]
    invalid_counts: tuple[CountByName, ...]
    key_stats: tuple[KeyStat, ...]


@dataclass(frozen=True)
class IssueCount(JsonModel):
    name: str
    count: int


@dataclass(frozen=True)
class ValidationReport(JsonModel):
    can_proceed: bool
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    issue_counts: tuple[IssueCount, ...]
    sampled_issues: tuple[ValidationIssue, ...]
    suppressed_issue_count: int
    table_stats: tuple[TableInspectionStat, ...]
    reference_stats: tuple[ReferenceStat, ...]


@dataclass(frozen=True)
class InspectionResult(JsonModel):
    manifest: DatasetManifest
    schema_registry: SchemaRegistry
    observed_schema: ObservedSchema
    report: ValidationReport

    @property
    def ok(self) -> bool:
        return self.report.can_proceed
