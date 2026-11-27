"""Lossless, immutable materialization of parsed SQL INSERT records."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping

from .errors import RawDataIntegrityError, SqlParseError
from .direct import canonical_row_key
from .inspector import _ParsedDataEvent, _inspect_sql_dataset, inspect_sql_dataset
from .models import (
    DatasetManifest,
    InspectionResult,
    JsonModel,
    ObservedSchema,
    SchemaRegistry,
    Severity,
    ValidationReport,
)
from .sql_parser import is_insert, iter_sql_statements, parse_insert, parse_insert_target


RawScalar = str | None


_BLOCKING_INSPECTION_CODES = frozenset(
    {
        "DDL_EXTRA_TABLE",
        "DDL_NULLABILITY_DIFFERENCE",
        "DDL_PRIMARY_KEY_DIFFERENCE",
        "DDL_EXTRA_COLUMN",
        "INSERT_MISSING_COLUMNS",
        "INSERT_EXTRA_COLUMNS",
        "UNKNOWN_INSERT_COLUMN",
        "FILE_TABLE_NAME_MISMATCH",
        "INSERT_SCHEMA_DIFFERENCE",
    }
)


@dataclass(frozen=True)
class RowStorageMeta:
    """Compact per-row metadata; source file strings are shared by the table."""

    row_id: str
    source_file_index: int
    source_line: int
    source_end_line: int
    source_statement_index: int
    record_hash: str
    duplicate_of_row_index: int | None = None


@dataclass(frozen=True)
class RowProvenance(JsonModel):
    row_id: str
    source_file: str
    source_line: int
    source_end_line: int
    source_statement_index: int
    record_hash: str
    is_duplicate: bool
    duplicate_of_row_id: str | None


@dataclass(frozen=True)
class RawRow:
    table_name: str
    row_index: int
    column_names: tuple[str, ...]
    values: tuple[RawScalar, ...]
    provenance: RowProvenance
    raw_statement: str

    def get(self, column_name: str) -> RawScalar:
        wanted = column_name.upper()
        try:
            index = self.column_names.index(wanted)
        except ValueError as error:
            raise KeyError(f"unknown column {self.table_name}.{wanted}") from error
        return self.values[index]

    def as_mapping(self) -> Mapping[str, RawScalar]:
        return MappingProxyType(dict(zip(self.column_names, self.values, strict=True)))


@dataclass(frozen=True)
class RawTable:
    schema_name: str
    name: str
    column_names: tuple[str, ...]
    column_values: tuple[tuple[RawScalar, ...], ...]
    source_files: tuple[str, ...]
    row_meta: tuple[RowStorageMeta, ...]
    raw_statements: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.column_names) != len(set(self.column_names)):
            raise ValueError(f"{self.name} contains duplicate column names")
        if len(self.column_names) != len(self.column_values):
            raise ValueError(f"{self.name} column names and values do not align")
        row_count = len(self.row_meta)
        if len(self.raw_statements) != row_count:
            raise ValueError(f"{self.name} raw statements and rows do not align")
        if any(len(values) != row_count for values in self.column_values):
            raise ValueError(f"{self.name} columns have different row counts")
        if any(
            not 0 <= meta.source_file_index < len(self.source_files)
            for meta in self.row_meta
        ):
            raise ValueError(f"{self.name} row metadata contains an invalid source file index")

    @property
    def row_count(self) -> int:
        return len(self.row_meta)

    @property
    def duplicate_row_count(self) -> int:
        return sum(meta.duplicate_of_row_index is not None for meta in self.row_meta)

    def column(self, column_name: str) -> tuple[RawScalar, ...]:
        wanted = column_name.upper()
        try:
            index = self.column_names.index(wanted)
        except ValueError as error:
            raise KeyError(f"unknown column {self.name}.{wanted}") from error
        return self.column_values[index]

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

    def row(self, row_index: int) -> RawRow:
        if row_index < 0:
            row_index += self.row_count
        if row_index < 0 or row_index >= self.row_count:
            raise IndexError(f"raw row index out of range: {row_index}")
        values = tuple(column[row_index] for column in self.column_values)
        return RawRow(
            table_name=self.name,
            row_index=row_index,
            column_names=self.column_names,
            values=values,
            provenance=self.provenance(row_index),
            raw_statement=self.raw_statements[row_index],
        )

    def get_row(self, row_id: str) -> RawRow:
        prefix = f"{self.name}:"
        if not row_id.startswith(prefix):
            raise KeyError(f"row id does not belong to {self.name}: {row_id}")
        try:
            ordinal = int(row_id[len(prefix) :])
        except ValueError as error:
            raise KeyError(f"invalid row id: {row_id}") from error
        index = ordinal - 1
        if index < 0 or index >= self.row_count or self.row_meta[index].row_id != row_id:
            raise KeyError(f"unknown row id: {row_id}")
        return self.row(index)

    def iter_rows(self) -> Iterator[RawRow]:
        for index in range(self.row_count):
            yield self.row(index)


@dataclass(frozen=True)
class RawTables:
    schema_registry: SchemaRegistry
    tables: tuple[RawTable, ...]

    def __post_init__(self) -> None:
        names = [table.name for table in self.tables]
        if len(names) != len(set(names)):
            raise ValueError("RawTables contains duplicate table names")

    @property
    def total_row_count(self) -> int:
        return sum(table.row_count for table in self.tables)

    def exists(self, table_name: str) -> bool:
        return self.find(table_name) is not None

    def find(self, table_name: str) -> RawTable | None:
        wanted = table_name.upper()
        return next((table for table in self.tables if table.name == wanted), None)

    def get(self, table_name: str) -> RawTable:
        table = self.find(table_name)
        if table is None:
            raise KeyError(f"unknown raw table: {table_name}")
        return table

    def row_count(self, table_name: str) -> int:
        return self.get(table_name).row_count


@dataclass(frozen=True)
class RejectedRecord(JsonModel):
    source_file: str
    source_line: int | None
    table_name: str | None
    message: str
    raw_excerpt: str | None


@dataclass(frozen=True)
class RawLoadIssue(JsonModel):
    issue_code: str
    severity: Severity
    message: str
    table_name: str | None = None
    source_file: str | None = None


@dataclass(frozen=True)
class RawTableLoadStat(JsonModel):
    table_name: str
    expected_row_count: int
    loaded_row_count: int
    rejected_row_count: int
    duplicate_row_count: int
    column_count: int


@dataclass(frozen=True)
class RawLoadReport(JsonModel):
    can_proceed: bool
    expected_row_count: int
    loaded_row_count: int
    rejected_row_count: int
    critical_count: int
    high_count: int
    source_hashes_verified: bool
    table_stats: tuple[RawTableLoadStat, ...]
    issues: tuple[RawLoadIssue, ...]


@dataclass(frozen=True)
class RawLoadResult:
    tables: RawTables
    manifest: DatasetManifest
    schema_registry: SchemaRegistry
    observed_schema: ObservedSchema
    inspection_report: ValidationReport
    report: RawLoadReport
    rejected_records: tuple[RejectedRecord, ...]


@dataclass
class _RawTableBuilder:
    schema_name: str
    name: str
    column_names: list[str]
    column_values: dict[str, list[RawScalar]]
    source_files: list[str] = field(default_factory=list)
    source_file_indexes: dict[str, int] = field(default_factory=dict)
    row_meta: list[RowStorageMeta] = field(default_factory=list)
    raw_statements: list[str] = field(default_factory=list)
    first_row_by_hash: dict[str, int] = field(default_factory=dict)
    rejected_row_count: int = 0

    @classmethod
    def create(cls, schema_name: str, name: str, columns: tuple[str, ...]) -> "_RawTableBuilder":
        return cls(
            schema_name=schema_name,
            name=name,
            column_names=list(columns),
            column_values={column: [] for column in columns},
        )

    def _ensure_column(self, column_name: str) -> None:
        if column_name in self.column_values:
            return
        self.column_names.append(column_name)
        self.column_values[column_name] = [None] * len(self.row_meta)

    def append(
        self,
        *,
        columns: tuple[str, ...],
        values: tuple[RawScalar, ...],
        source_file: str,
        source_line: int,
        source_end_line: int,
        source_statement_index: int,
        raw_statement: str,
    ) -> None:
        for column in columns:
            self._ensure_column(column)
        mapping = dict(zip(columns, values, strict=True))
        for column in self.column_names:
            self.column_values[column].append(mapping.get(column))
        record_key = canonical_row_key(mapping)
        duplicate_of = self.first_row_by_hash.get(record_key)
        row_index = len(self.row_meta)
        self.first_row_by_hash.setdefault(record_key, row_index)
        file_index = self.source_file_indexes.get(source_file)
        if file_index is None:
            file_index = len(self.source_files)
            self.source_files.append(source_file)
            self.source_file_indexes[source_file] = file_index
        self.row_meta.append(
            RowStorageMeta(
                row_id=f"{self.name}:{row_index + 1:08d}",
                source_file_index=file_index,
                source_line=source_line,
                source_end_line=source_end_line,
                source_statement_index=source_statement_index,
                record_hash=record_key,
                duplicate_of_row_index=duplicate_of,
            )
        )
        self.raw_statements.append(raw_statement)

    def freeze(self) -> RawTable:
        return RawTable(
            schema_name=self.schema_name,
            name=self.name,
            column_names=tuple(self.column_names),
            column_values=tuple(tuple(self.column_values[column]) for column in self.column_names),
            source_files=tuple(self.source_files),
            row_meta=tuple(self.row_meta),
            raw_statements=tuple(self.raw_statements),
        )


def load_raw_tables(
    dataset_dir: str | Path,
    *,
    inspection_result: InspectionResult | None = None,
    contract_path: str | Path | None = None,
    strict: bool = True,
    verify_source_hashes: bool = False,
) -> RawLoadResult:
    """Materialize parsed INSERT rows without project-level file hash gates.

    ``verify_source_hashes`` remains as a compatibility argument for callers
    of the old API. It is intentionally ignored; normal SQL/schema/result
    validation remains active.
    """
    root = Path(dataset_dir).resolve()
    parsed_events: list[_ParsedDataEvent] | None = None
    if inspection_result is None:
        parsed_events = []
        inspection = _inspect_sql_dataset(
            root,
            contract_path=contract_path,
            strict=False,
            _parsed_data_sink=parsed_events.append,
        )
    else:
        inspection = inspection_result
    if Path(inspection.manifest.dataset_root).resolve() != root:
        raise ValueError("inspection result belongs to a different dataset directory")
    registry = inspection.schema_registry

    observed_by_name = {table.name: table for table in inspection.observed_schema.tables}
    builders: dict[str, _RawTableBuilder] = {}
    ordered_names: list[str] = []
    for table_contract in registry.tables:
        observed = observed_by_name.get(table_contract.name)
        columns = (
            tuple(column.name for column in observed.columns)
            if observed is not None
            else tuple(column.name for column in table_contract.columns)
        )
        builders[table_contract.name] = _RawTableBuilder.create(
            table_contract.schema_name, table_contract.name, columns
        )
        ordered_names.append(table_contract.name)

    rejected: list[RejectedRecord] = []
    issues: list[RawLoadIssue] = []
    if parsed_events is None:
        parsed_events = []
        for file_manifest in inspection.manifest.files:
            if file_manifest.role != "data":
                continue
            path = root / Path(file_manifest.relative_path)
            try:
                for statement_index, statement in enumerate(
                    iter_sql_statements(path, file_manifest.encoding), start=1
                ):
                    if not is_insert(statement):
                        continue
                    try:
                        record = parse_insert(statement)
                    except SqlParseError as error:
                        target = parse_insert_target(statement)
                        parsed_events.append(
                            _ParsedDataEvent(
                                source_file=file_manifest.relative_path,
                                statement_index=statement_index,
                                source_line=statement.start_line,
                                source_end_line=statement.end_line,
                                raw_statement=statement.text,
                                record=None,
                                error_message=str(error),
                                target_table=target[1] if target else None,
                            )
                        )
                        continue
                    parsed_events.append(
                        _ParsedDataEvent(
                            source_file=file_manifest.relative_path,
                            statement_index=statement_index,
                            source_line=statement.start_line,
                            source_end_line=statement.end_line,
                            raw_statement=statement.text,
                            record=record,
                            error_message=None,
                            target_table=record.table_name,
                        )
                    )
            except (SqlParseError, UnicodeError) as error:
                parsed_events.append(
                    _ParsedDataEvent(
                        source_file=file_manifest.relative_path,
                        statement_index=None,
                        source_line=None,
                        source_end_line=None,
                        raw_statement=None,
                        record=None,
                        error_message=str(error),
                        target_table=None,
                    )
                )

    for event in parsed_events:
        if event.error_message is not None:
            if event.target_table in builders:
                builders[event.target_table].rejected_row_count += 1
            rejected.append(
                RejectedRecord(
                    source_file=event.source_file,
                    source_line=event.source_line,
                    table_name=event.target_table,
                    message=event.error_message,
                    raw_excerpt=(
                        event.raw_statement[:500]
                        if event.raw_statement is not None
                        else None
                    ),
                )
            )
            continue
        record = event.record
        if record is None:
            raise RuntimeError("parsed SQL event contains neither a record nor an error")
        builder = builders.get(record.table_name)
        if record.schema_name and record.schema_name != registry.schema_name:
            if builder is not None:
                builder.rejected_row_count += 1
            rejected.append(
                RejectedRecord(
                    source_file=event.source_file,
                    source_line=event.source_line,
                    table_name=record.table_name,
                    message=(
                        f"INSERT schema {record.schema_name} does not match "
                        f"contract schema {registry.schema_name}"
                    ),
                    raw_excerpt=(event.raw_statement or "")[:500],
                )
            )
            continue
        if builder is None:
            builder = _RawTableBuilder.create(
                record.schema_name or registry.schema_name,
                record.table_name,
                record.columns,
            )
            builders[record.table_name] = builder
            ordered_names.append(record.table_name)
        if (
            event.source_line is None
            or event.source_end_line is None
            or event.statement_index is None
            or event.raw_statement is None
        ):
            raise RuntimeError("parsed INSERT event is missing source provenance")
        builder.append(
            columns=record.columns,
            values=record.values,
            source_file=event.source_file,
            source_line=event.source_line,
            source_end_line=event.source_end_line,
            source_statement_index=event.statement_index,
            raw_statement=event.raw_statement,
        )
    parsed_events.clear()

    frozen_tables = tuple(builders[name].freeze() for name in ordered_names)
    raw_tables = RawTables(schema_registry=registry, tables=frozen_tables)
    expected_by_table = {
        item.table_name: item.row_count for item in inspection.manifest.table_row_counts
    }
    table_stats: list[RawTableLoadStat] = []
    critical_count = 0
    high_count = 0
    for table in frozen_tables:
        expected = expected_by_table.get(table.name, 0)
        rejected_count = builders[table.name].rejected_row_count
        if table.row_count != expected:
            critical_count += 1
            issues.append(
                RawLoadIssue(
                    issue_code="RAW_TABLE_ROW_COUNT_MISMATCH",
                    severity=Severity.CRITICAL,
                    message=f"expected {expected} rows but loaded {table.row_count}",
                    table_name=table.name,
                )
            )
        table_stats.append(
            RawTableLoadStat(
                table_name=table.name,
                expected_row_count=expected,
                loaded_row_count=table.row_count,
                rejected_row_count=rejected_count,
                duplicate_row_count=table.duplicate_row_count,
                column_count=len(table.column_names),
            )
        )

    if raw_tables.total_row_count != inspection.manifest.parsed_row_count:
        critical_count += 1
        issues.append(
            RawLoadIssue(
                issue_code="RAW_TOTAL_ROW_COUNT_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"manifest parsed {inspection.manifest.parsed_row_count} rows but "
                    f"RawTables loaded {raw_tables.total_row_count}"
                ),
            )
        )
    if len(rejected) != inspection.manifest.failed_insert_count:
        critical_count += 1
        issues.append(
            RawLoadIssue(
                issue_code="RAW_REJECTED_COUNT_MISMATCH",
                severity=Severity.CRITICAL,
                message=(
                    f"manifest reports {inspection.manifest.failed_insert_count} failed INSERTs "
                    f"but raw loader rejected {len(rejected)} records"
                ),
            )
        )

    # Legacy report field retained for JSON/API compatibility. It is no
    # longer a claim made by the loader and is never used as an input gate.
    source_hashes_verified = False

    if not inspection.report.can_proceed:
        high_count += 1
        issues.append(
            RawLoadIssue(
                issue_code="INSPECTION_NOT_TRUSTED",
                severity=Severity.HIGH,
                message="the preceding dataset inspection contains critical issues",
            )
        )
    inspection_issue_counts = {
        item.name: item.count for item in inspection.report.issue_counts
    }
    for issue_code in sorted(_BLOCKING_INSPECTION_CODES):
        occurrence_count = inspection_issue_counts.get(issue_code, 0)
        if occurrence_count == 0:
            continue
        high_count += occurrence_count
        issues.append(
            RawLoadIssue(
                issue_code="BLOCKING_INSPECTION_ISSUE",
                severity=Severity.HIGH,
                message=(
                    f"inspection found {occurrence_count} occurrence(s) of "
                    f"{issue_code}; RawTables cannot be trusted"
                ),
            )
        )
    report = RawLoadReport(
        can_proceed=(
            critical_count == 0
            and high_count == 0
            and inspection.report.can_proceed
        ),
        expected_row_count=inspection.manifest.parsed_row_count,
        loaded_row_count=raw_tables.total_row_count,
        rejected_row_count=len(rejected),
        critical_count=critical_count,
        high_count=high_count,
        source_hashes_verified=source_hashes_verified,
        table_stats=tuple(table_stats),
        issues=tuple(issues),
    )
    result = RawLoadResult(
        tables=raw_tables,
        manifest=inspection.manifest,
        schema_registry=registry,
        observed_schema=inspection.observed_schema,
        inspection_report=inspection.report,
        report=report,
        rejected_records=tuple(rejected),
    )
    if strict and not report.can_proceed:
        raise RawDataIntegrityError(result)
    return result
