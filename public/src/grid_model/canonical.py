"""Immutable, typed business tables derived from lossless RawTables."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping

from .errors import CanonicalizationError
from .models import CountByName, IssueCount, JsonModel, SchemaRegistry, Severity
from .raw import (
    RawLoadResult,
    RawTable,
    RawTables,
    RowProvenance,
    RowStorageMeta,
    load_raw_tables,
)
from .schema import dynamic_rule_for_column
from .value_parsing import parse_timestamp


class SwitchState(str, Enum):
    OPEN = "0"
    CLOSED = "1"
    UNKNOWN = "UNKNOWN"


CanonicalScalar = str | Decimal | datetime | SwitchState | None
PREPROCESSING_VERSION = "1.0.0"



@dataclass(frozen=True)
class CanonicalColumnInfo(JsonModel):
    name: str
    logical_type: str
    role: str


@dataclass(frozen=True)
class CanonicalRow:
    table_name: str
    row_index: int
    raw_row_id: str
    column_names: tuple[str, ...]
    values: tuple[CanonicalScalar, ...]
    provenance: RowProvenance

    def get(self, column_name: str) -> CanonicalScalar:
        wanted = column_name.upper()
        try:
            index = self.column_names.index(wanted)
        except ValueError as error:
            raise KeyError(f"unknown column {self.table_name}.{wanted}") from error
        return self.values[index]

    def as_mapping(self) -> Mapping[str, CanonicalScalar]:
        return MappingProxyType(dict(zip(self.column_names, self.values, strict=True)))


@dataclass(frozen=True)
class CanonicalTable:
    schema_name: str
    name: str
    columns: tuple[CanonicalColumnInfo, ...]
    column_values: tuple[tuple[CanonicalScalar, ...], ...]
    source_files: tuple[str, ...]
    row_meta: tuple[RowStorageMeta, ...]

    def __post_init__(self) -> None:
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.name} contains duplicate canonical columns")
        if len(self.columns) != len(self.column_values):
            raise ValueError(f"{self.name} canonical columns and values do not align")
        if any(len(values) != len(self.row_meta) for values in self.column_values):
            raise ValueError(f"{self.name} canonical columns have different row counts")

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def row_count(self) -> int:
        return len(self.row_meta)

    @property
    def duplicate_row_count(self) -> int:
        return sum(meta.duplicate_of_row_index is not None for meta in self.row_meta)

    def column(self, column_name: str) -> tuple[CanonicalScalar, ...]:
        wanted = column_name.upper()
        try:
            index = self.column_names.index(wanted)
        except ValueError as error:
            raise KeyError(f"unknown column {self.name}.{wanted}") from error
        return self.column_values[index]

    def columns_by_role(self, role: str) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.role == role)

    @property
    def measurement_value_columns(self) -> tuple[str, ...]:
        return self.columns_by_role("measurement_value")

    def provenance(self, row_index: int) -> RowProvenance:
        meta = self.row_meta[row_index]
        duplicate_id = (
            self.row_meta[meta.duplicate_of_row_index].row_id
            if meta.duplicate_of_row_index is not None
            else None
        )
        return RowProvenance(
            row_id=meta.row_id,
            source_file=self.source_files[meta.source_file_index],
            source_line=meta.source_line,
            source_end_line=meta.source_end_line,
            source_statement_index=meta.source_statement_index,
            record_hash=meta.record_hash,
            is_duplicate=meta.duplicate_of_row_index is not None,
            duplicate_of_row_id=duplicate_id,
        )

    def row(self, row_index: int) -> CanonicalRow:
        if row_index < 0:
            row_index += self.row_count
        if row_index < 0 or row_index >= self.row_count:
            raise IndexError(f"canonical row index out of range: {row_index}")
        provenance = self.provenance(row_index)
        return CanonicalRow(
            table_name=self.name,
            row_index=row_index,
            raw_row_id=provenance.row_id,
            column_names=self.column_names,
            values=tuple(column[row_index] for column in self.column_values),
            provenance=provenance,
        )

    def get_row(self, row_id: str) -> CanonicalRow:
        prefix = f"{self.name}:"
        if not row_id.startswith(prefix):
            raise KeyError(f"row id does not belong to {self.name}: {row_id}")
        index = next(
            (
                row_index
                for row_index, meta in enumerate(self.row_meta)
                if meta.row_id == row_id
            ),
            None,
        )
        if index is None:
            raise KeyError(f"unknown row id: {row_id}")
        return self.row(index)

    def iter_rows(self) -> Iterator[CanonicalRow]:
        for index in range(self.row_count):
            yield self.row(index)


@dataclass(frozen=True)
class CanonicalTables:
    schema_registry: SchemaRegistry
    tables: tuple[CanonicalTable, ...]

    def __post_init__(self) -> None:
        names = [table.name for table in self.tables]
        if len(names) != len(set(names)):
            raise ValueError("CanonicalTables contains duplicate table names")

    @property
    def total_row_count(self) -> int:
        return sum(table.row_count for table in self.tables)

    def exists(self, table_name: str) -> bool:
        return self.find(table_name) is not None

    def find(self, table_name: str) -> CanonicalTable | None:
        wanted = table_name.upper()
        return next((table for table in self.tables if table.name == wanted), None)

    def get(self, table_name: str) -> CanonicalTable:
        table = self.find(table_name)
        if table is None:
            raise KeyError(f"unknown canonical table: {table_name}")
        return table

    def row_count(self, table_name: str) -> int:
        return self.get(table_name).row_count


@dataclass(frozen=True)
class CanonicalizationIssue(JsonModel):
    issue_code: str
    severity: Severity
    message: str
    row_id: str | None = None
    table_name: str | None = None
    field_name: str | None = None
    raw_value: str | None = None
    source_file: str | None = None
    source_line: int | None = None


@dataclass(frozen=True)
class CanonicalTableStat(JsonModel):
    table_name: str
    input_row_count: int
    output_row_count: int
    raw_null_count: int
    unknown_state_count: int
    failed_conversion_count: int
    values_by_logical_type: tuple[CountByName, ...]


@dataclass(frozen=True)
class CanonicalDeduplicationDecision(JsonModel):
    key_values: tuple[CanonicalScalar, ...]
    kept_row_id: str
    dropped_row_id: str


@dataclass(frozen=True)
class CanonicalDeduplicationStat(JsonModel):
    rule_id: str
    table_name: str
    key_columns: tuple[str, ...]
    input_row_count: int
    output_row_count: int
    duplicate_group_count: int
    dropped_row_count: int
    conflicting_group_count: int
    missing_key_row_count: int
    sampled_decisions: tuple[CanonicalDeduplicationDecision, ...]
    suppressed_decision_count: int


@dataclass(frozen=True)
class CanonicalValueCorrectionStat(JsonModel):
    rule_id: str
    table_name: str
    column_name: str
    original_value: CanonicalScalar
    corrected_value: CanonicalScalar
    corrected_count: int
    sampled_row_ids: tuple[str, ...]
    suppressed_row_count: int


@dataclass(frozen=True)
class CanonicalizationReport(JsonModel):
    can_proceed: bool
    preprocessing_version: str
    input_row_count: int
    output_row_count: int
    deduplicated_row_count: int
    corrected_value_count: int
    failed_conversion_count: int
    critical_count: int
    high_count: int
    medium_count: int
    issue_counts: tuple[IssueCount, ...]
    sampled_issues: tuple[CanonicalizationIssue, ...]
    suppressed_issue_count: int
    values_by_logical_type: tuple[CountByName, ...]
    table_stats: tuple[CanonicalTableStat, ...]
    deduplication_stats: tuple[CanonicalDeduplicationStat, ...]
    value_correction_stats: tuple[CanonicalValueCorrectionStat, ...]


@dataclass(frozen=True)
class CanonicalizationResult:
    tables: CanonicalTables
    report: CanonicalizationReport
    raw_tables: RawTables
    raw_load_result: RawLoadResult | None = None


class _CanonicalIssueCollector:
    def __init__(self, max_samples: int) -> None:
        self.max_samples = max_samples
        self.samples: list[CanonicalizationIssue] = []
        self.by_code: Counter[str] = Counter()
        self.by_severity: Counter[Severity] = Counter()

    def add(self, issue: CanonicalizationIssue, occurrences: int = 1) -> None:
        self.by_code[issue.issue_code] += occurrences
        self.by_severity[issue.severity] += occurrences
        if len(self.samples) < self.max_samples:
            self.samples.append(issue)

    @property
    def total_count(self) -> int:
        return sum(self.by_code.values())


def _convert_value(
    value: str | None,
    logical_type: str,
) -> tuple[CanonicalScalar, str | None]:
    if value is None:
        if logical_type == "switch_state":
            return SwitchState.UNKNOWN, None
        return None, None
    if logical_type in {"identifier", "code", "string"}:
        return value, None
    if logical_type == "raw":
        return value, None
    if logical_type == "decimal":
        try:
            converted = Decimal(value)
        except (InvalidOperation, ValueError):
            return None, "value is not a valid decimal"
        if not converted.is_finite():
            return None, "decimal value must be finite"
        return converted, None
    if logical_type == "timestamp":
        try:
            return parse_timestamp(value), None
        except ValueError:
            return None, "value is not a valid timestamp"
    if logical_type == "switch_state":
        if value == "0":
            return SwitchState.OPEN, None
        if value == "1":
            return SwitchState.CLOSED, None
        return SwitchState.UNKNOWN, "switch state must be 0 or 1"
    return value, f"unsupported logical type: {logical_type}"


def _remap_row_meta(
    row_meta: tuple[RowStorageMeta, ...],
    keep_indexes: tuple[int, ...],
) -> tuple[RowStorageMeta, ...]:
    old_to_new = {
        old_index: new_index
        for new_index, old_index in enumerate(keep_indexes)
    }
    return tuple(
        replace(
            row_meta[old_index],
            duplicate_of_row_index=old_to_new.get(
                row_meta[old_index].duplicate_of_row_index
            ),
        )
        for old_index in keep_indexes
    )









def _preserve_input_values(table, collector, *, max_samples):
    """Normalize scalar types without rewriting source codes or merging rows."""
    return table, None, ()

def canonicalize_tables(
    raw: RawLoadResult | RawTables,
    *,
    schema_registry: SchemaRegistry | None = None,
    strict: bool = True,
    max_issue_samples: int = 1000,
) -> CanonicalizationResult:
    """Convert raw values and apply model, provenance-preserving preprocessing."""
    raw_tables = raw.tables if isinstance(raw, RawLoadResult) else raw
    registry = schema_registry or raw_tables.schema_registry
    raw_is_load_result = isinstance(raw, RawLoadResult)
    raw_trusted = raw.report.can_proceed if raw_is_load_result else False
    collector = _CanonicalIssueCollector(max_issue_samples)
    if not raw_is_load_result:
        collector.add(
            CanonicalizationIssue(
                issue_code="RAW_TABLES_UNVERIFIED",
                severity=Severity.CRITICAL,
                message=(
                    "bare RawTables do not carry a verified load report; pass "
                    "RawLoadResult from load_raw_tables instead"
                ),
            )
        )
    elif not raw_trusted:
        collector.add(
            CanonicalizationIssue(
                issue_code="RAW_LOAD_NOT_TRUSTED",
                severity=Severity.CRITICAL,
                message="RawLoadResult is not trusted and cannot produce trusted canonical data",
            )
        )
    canonical_tables: list[CanonicalTable] = []
    global_type_counts: Counter[str] = Counter()
    table_stats: list[CanonicalTableStat] = []
    deduplication_stats: list[CanonicalDeduplicationStat] = []
    value_correction_stats: list[CanonicalValueCorrectionStat] = []
    failed_total = 0
    critical_count = 0
    high_count = 0

    if not raw_trusted:
        critical_count += 1
        collector.add(
            CanonicalizationIssue(
                issue_code="RAW_TABLES_NOT_TRUSTED",
                severity=Severity.CRITICAL,
                message="RawTables did not pass row-level reconciliation",
            )
        )

    for raw_table in raw_tables.tables:
        contract = registry.table(raw_table.name)
        column_info: list[CanonicalColumnInfo] = []
        canonical_columns: list[tuple[CanonicalScalar, ...]] = []
        table_type_counts: Counter[str] = Counter()
        raw_null_count = 0
        unknown_state_count = 0
        table_failures = 0

        if contract is not None:
            for rule in contract.dynamic_columns:
                matched = sum(
                    1
                    for name in raw_table.column_names
                    if dynamic_rule_for_column(contract, name) == rule
                )
                if matched < rule.min_count:
                    high_count += 1
                    collector.add(
                        CanonicalizationIssue(
                            issue_code="MISSING_DYNAMIC_COLUMNS",
                            severity=Severity.HIGH,
                            message=(
                                f"dynamic rule {rule.pattern} requires at least {rule.min_count} "
                                f"column(s), found {matched}"
                            ),
                            table_name=raw_table.name,
                        )
                    )

        for column_index, column_name in enumerate(raw_table.column_names):
            contract_column = contract.column(column_name) if contract is not None else None
            dynamic_rule = (
                dynamic_rule_for_column(contract, column_name)
                if contract is not None and contract_column is None
                else None
            )
            if contract_column is not None:
                logical_type = contract_column.logical_type
                role = contract_column.role
            elif dynamic_rule is not None:
                logical_type = dynamic_rule.logical_type
                role = dynamic_rule.role
            else:
                logical_type = "raw"
                role = "unknown"
                high_count += 1
                collector.add(
                    CanonicalizationIssue(
                        issue_code="UNKNOWN_CANONICAL_COLUMN",
                        severity=Severity.HIGH,
                        message="column has no canonical contract; raw string values were preserved",
                        table_name=raw_table.name,
                        field_name=column_name,
                    )
                )
            column_info.append(
                CanonicalColumnInfo(
                    name=column_name,
                    logical_type=logical_type,
                    role=role,
                )
            )
            converted_values: list[CanonicalScalar] = []
            for row_index, raw_value in enumerate(raw_table.column_values[column_index]):
                if raw_value is None:
                    raw_null_count += 1
                converted, error = _convert_value(raw_value, logical_type)
                if converted is SwitchState.UNKNOWN:
                    unknown_state_count += 1
                if raw_value is not None:
                    table_type_counts[logical_type] += 1
                    global_type_counts[logical_type] += 1
                if error is not None:
                    table_failures += 1
                    failed_total += 1
                    provenance = raw_table.provenance(row_index)
                    collector.add(
                        CanonicalizationIssue(
                            issue_code=f"CANONICAL_{logical_type.upper()}_CONVERSION_FAILED",
                            severity=Severity.MEDIUM,
                            message=error,
                            row_id=provenance.row_id,
                            table_name=raw_table.name,
                            field_name=column_name,
                            raw_value=raw_value,
                            source_file=provenance.source_file,
                            source_line=provenance.source_line,
                        )
                    )
                converted_values.append(converted)
            canonical_columns.append(tuple(converted_values))

        source_table = CanonicalTable(
            schema_name=raw_table.schema_name,
            name=raw_table.name,
            columns=tuple(column_info),
            column_values=tuple(canonical_columns),
            source_files=raw_table.source_files,
            row_meta=raw_table.row_meta,
        )
        if source_table.row_count != raw_table.row_count:
            critical_count += 1
            collector.add(
                CanonicalizationIssue(
                    issue_code="CANONICAL_ROW_COUNT_MISMATCH",
                    severity=Severity.CRITICAL,
                    message="canonical table row count differs from raw table",
                    table_name=raw_table.name,
                )
            )
        (
            canonical_table,
            deduplication_stat,
            correction_stats,
        ) = _preserve_input_values(
            source_table,
            collector,
            max_samples=max_issue_samples,
        )
        if deduplication_stat is not None:
            deduplication_stats.append(deduplication_stat)
        value_correction_stats.extend(correction_stats)
        canonical_tables.append(canonical_table)
        table_stats.append(
            CanonicalTableStat(
                table_name=raw_table.name,
                input_row_count=raw_table.row_count,
                output_row_count=canonical_table.row_count,
                raw_null_count=raw_null_count,
                unknown_state_count=unknown_state_count,
                failed_conversion_count=table_failures,
                values_by_logical_type=tuple(
                    CountByName(name=name, count=count)
                    for name, count in sorted(table_type_counts.items())
                ),
            )
        )

    tables = CanonicalTables(schema_registry=registry, tables=tuple(canonical_tables))
    deduplicated_row_count = sum(
        stat.dropped_row_count for stat in deduplication_stats
    )
    corrected_value_count = sum(
        stat.corrected_count for stat in value_correction_stats
    )
    if (
        tables.total_row_count
        != raw_tables.total_row_count - deduplicated_row_count
    ):
        critical_count += 1
        collector.add(
            CanonicalizationIssue(
                issue_code="CANONICAL_TOTAL_ROW_COUNT_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    "canonical total row count does not reconcile with model "
                    "deduplication decisions"
                ),
            )
        )
    critical_count = collector.by_severity[Severity.CRITICAL]
    high_count = collector.by_severity[Severity.HIGH]
    medium_count = collector.by_severity[Severity.MEDIUM]
    report = CanonicalizationReport(
        can_proceed=(
            raw_trusted
            and critical_count == 0
            and high_count == 0
            and failed_total == 0
        ),
        preprocessing_version=PREPROCESSING_VERSION,
        input_row_count=raw_tables.total_row_count,
        output_row_count=tables.total_row_count,
        deduplicated_row_count=deduplicated_row_count,
        corrected_value_count=corrected_value_count,
        failed_conversion_count=failed_total,
        critical_count=critical_count,
        high_count=high_count,
        medium_count=medium_count,
        issue_counts=tuple(
            IssueCount(name=name, count=count)
            for name, count in sorted(collector.by_code.items())
        ),
        sampled_issues=tuple(collector.samples),
        suppressed_issue_count=max(collector.total_count - len(collector.samples), 0),
        values_by_logical_type=tuple(
            CountByName(name=name, count=count)
            for name, count in sorted(global_type_counts.items())
        ),
        table_stats=tuple(table_stats),
        deduplication_stats=tuple(deduplication_stats),
        value_correction_stats=tuple(value_correction_stats),
    )
    result = CanonicalizationResult(
        tables=tables,
        report=report,
        raw_tables=raw_tables,
        raw_load_result=raw if isinstance(raw, RawLoadResult) else None,
    )
    if strict and not report.can_proceed:
        raise CanonicalizationError(result)
    return result


def load_canonical_tables(
    dataset_dir: str | Path,
    *,
    contract_path: str | Path | None = None,
    strict: bool = True,
    verify_source_hashes: bool = False,
    max_issue_samples: int = 1000,
) -> CanonicalizationResult:
    """Inspect, load RawTables, and canonicalize them in one public call."""
    raw_result = load_raw_tables(
        dataset_dir,
        contract_path=contract_path,
        strict=strict,
        verify_source_hashes=verify_source_hashes,
    )
    return canonicalize_tables(
        raw_result,
        strict=strict,
        max_issue_samples=max_issue_samples,
    )
