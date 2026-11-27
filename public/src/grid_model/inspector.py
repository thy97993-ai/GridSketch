"""Dataset discovery, manifest construction and read-only SQL validation."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Iterable

from .encoding import detect_encoding
from .direct import canonical_row_key, file_descriptor, tree_descriptor
from .errors import DatasetValidationError, SqlParseError
from .models import (
    CountByName,
    DatasetManifest,
    FileManifest,
    InspectionResult,
    IssueCount,
    KeyStat,
    ObservedSchema,
    ReferenceRule,
    ReferenceStat,
    SchemaRegistry,
    Severity,
    TableInspectionStat,
    TableRowCount,
    ValidationIssue,
    ValidationReport,
)
from .schema import dynamic_rule_for_column, load_schema_registry
from .value_parsing import parse_timestamp
from .sql_parser import (
    InsertRecord,
    is_create_table,
    is_insert,
    iter_sql_statements,
    parse_insert,
    parse_insert_target,
    parse_observed_schema,
)


MANIFEST_VERSION = "1.0.0"


def _short(value: object, limit: int = 240) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _IssueCollector:
    def __init__(self, max_samples: int) -> None:
        self.max_samples = max_samples
        self.samples: list[ValidationIssue] = []
        self.by_code: Counter[str] = Counter()
        self.by_severity: Counter[Severity] = Counter()
        self.total_occurrences = 0

    def add(self, issue: ValidationIssue, *, occurrences: int = 1) -> None:
        occurrences = max(int(occurrences), 1)
        self.by_code[issue.issue_code] += occurrences
        self.by_severity[issue.severity] += occurrences
        self.total_occurrences += occurrences
        if len(self.samples) < self.max_samples:
            self.samples.append(issue)


@dataclass
class _FileScan:
    role: str
    encoding: str
    statement_count: int = 0
    create_table_count: int = 0
    insert_count: int = 0
    parsed_insert_count: int = 0
    failed_insert_count: int = 0
    parse_error_count: int = 0
    tables: set[str] = field(default_factory=set)
    signatures: set[tuple[str, ...]] = field(default_factory=set)


@dataclass(frozen=True)
class _ParsedDataEvent:
    """One data-file parse result retained only for the immediate raw load."""

    source_file: str
    statement_index: int | None
    source_line: int | None
    source_end_line: int | None
    raw_statement: str | None
    record: InsertRecord | None
    error_message: str | None
    target_table: str | None


@dataclass
class _TableAccumulator:
    table_name: str
    insert_count: int = 0
    parsed_row_count: int = 0
    failed_row_count: int = 0
    signatures: set[tuple[str, ...]] = field(default_factory=set)
    null_counts: Counter[str] = field(default_factory=Counter)
    invalid_counts: Counter[str] = field(default_factory=Counter)
    seen_row_keys: set[str] = field(default_factory=set)
    full_row_duplicate_count: int = 0
    key_counts: dict[str, Counter[tuple[str | None, ...]]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    key_null_counts: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class _Location:
    source_file: str
    source_line: int
    record_id: str | None


def _record_id(record: InsertRecord, registry: SchemaRegistry) -> str | None:
    table = registry.table(record.table_name)
    if table is None or not table.keys:
        return None
    mapping = record.as_mapping()
    values = [mapping.get(column) for column in table.keys[0].columns]
    if not values or any(value is None for value in values):
        return None
    return "|".join(str(value) for value in values)


def _logical_value_is_valid(logical_type: str, value: str) -> bool:
    if logical_type == "decimal":
        try:
            converted = Decimal(value)
        except (InvalidOperation, ValueError):
            return False
        return converted.is_finite()
    elif logical_type == "timestamp":
        try:
            parse_timestamp(value)
        except ValueError:
            return False
    elif logical_type == "switch_state":
        return value in {"0", "1"}
    return True


def _validate_record(
    record: InsertRecord,
    accumulator: _TableAccumulator,
    registry: SchemaRegistry,
    collector: _IssueCollector,
    relative_path: str,
    indexed_values: dict[tuple[str, str], set[str]],
    reference_counts: dict[tuple[str, str, int], Counter[str]],
    reference_null_counts: Counter[tuple[str, str, int]],
    value_locations: dict[tuple[str, str, str], _Location],
    indexed_columns: set[tuple[str, str]],
) -> None:
    table = registry.table(record.table_name)
    mapping = record.as_mapping()
    record_id = _record_id(record, registry)
    accumulator.insert_count += 1
    accumulator.parsed_row_count += 1
    accumulator.signatures.add(record.columns)

    canonical_row = tuple(sorted(mapping.items()))
    row_key = canonical_row_key(mapping)
    if row_key in accumulator.seen_row_keys:
        accumulator.full_row_duplicate_count += 1
        collector.add(
            ValidationIssue(
                issue_code="DUPLICATE_FULL_ROW",
                severity=Severity.MEDIUM,
                message="完整记录与此前记录重复；原始记录已保留",
                source_file=relative_path,
                source_line=record.source_line,
                table_name=record.table_name,
                record_id=record_id,
                raw_value=_short(canonical_row),
            )
        )
    else:
        accumulator.seen_row_keys.add(row_key)

    if table is None:
        collector.add(
            ValidationIssue(
                issue_code="UNKNOWN_INSERT_TABLE",
                severity=Severity.CRITICAL,
                message=f"INSERT 指向契约中不存在的表 {record.table_name}",
                source_file=relative_path,
                source_line=record.source_line,
                table_name=record.table_name,
            )
        )
        return

    if record.schema_name and record.schema_name != registry.schema_name:
        collector.add(
            ValidationIssue(
                issue_code="INSERT_SCHEMA_DIFFERENCE",
                severity=Severity.HIGH,
                message=f"INSERT schema 为 {record.schema_name}，契约为 {registry.schema_name}",
                source_file=relative_path,
                source_line=record.source_line,
                table_name=record.table_name,
                record_id=record_id,
            )
        )

    for column_name, value in mapping.items():
        contract_column = table.column(column_name)
        dynamic_rule = None if contract_column else dynamic_rule_for_column(table, column_name)
        if contract_column is None and dynamic_rule is None:
            collector.add(
                ValidationIssue(
                    issue_code="UNKNOWN_INSERT_COLUMN",
                    severity=Severity.HIGH,
                    message=f"字段 {column_name} 不在表结构契约中",
                    source_file=relative_path,
                    source_line=record.source_line,
                    table_name=record.table_name,
                    record_id=record_id,
                    field_name=column_name,
                    raw_value=_short(value),
                )
            )
            continue
        if value is None:
            accumulator.null_counts[column_name] += 1
        else:
            logical_type = (
                contract_column.logical_type if contract_column is not None else dynamic_rule.logical_type
            )
            if not _logical_value_is_valid(logical_type, value):
                accumulator.invalid_counts[column_name] += 1
                collector.add(
                    ValidationIssue(
                        issue_code=f"INVALID_{logical_type.upper()}",
                        severity=Severity.MEDIUM,
                        message=f"字段值不符合 {logical_type} 语义，原值已保留",
                        source_file=relative_path,
                        source_line=record.source_line,
                        table_name=record.table_name,
                        record_id=record_id,
                        field_name=column_name,
                        raw_value=_short(value),
                    )
                )

        if value is not None and (record.table_name, column_name) in indexed_columns:
            indexed_values[(record.table_name, column_name)].add(value)
        if contract_column is not None:
            for rule_index, _ in enumerate(contract_column.references):
                ref_key = (record.table_name, column_name, rule_index)
                if value is None or value == "":
                    reference_null_counts[ref_key] += 1
                else:
                    reference_counts[ref_key][value] += 1
                    value_locations.setdefault(
                        (record.table_name, column_name, value),
                        _Location(relative_path, record.source_line, record_id),
                    )

    for key in table.keys:
        values = tuple(mapping.get(column) for column in key.columns)
        if any(value is None or value == "" for value in values):
            accumulator.key_null_counts[key.name] += 1
        elif key.validate_uniqueness:
            accumulator.key_counts[key.name][values] += 1


def _validate_signature(
    table_name: str,
    signature: tuple[str, ...],
    registry: SchemaRegistry,
    collector: _IssueCollector,
) -> None:
    table = registry.table(table_name)
    if table is None:
        return
    actual = set(signature)
    dynamic_matches = {
        column
        for column in signature
        if dynamic_rule_for_column(table, column) is not None
    }
    missing: list[str] = []
    for column in table.columns:
        if column.name in actual:
            continue
        if not column.required:
            continue
        replaceable = any(
            column.name in rule.replaces
            and any(re.fullmatch(rule.pattern, item, re.IGNORECASE) for item in dynamic_matches)
            for rule in table.dynamic_columns
        )
        if not replaceable:
            missing.append(column.name)
    extra = [
        column
        for column in signature
        if table.column(column) is None and column not in dynamic_matches
    ]
    if missing:
        collector.add(
            ValidationIssue(
                issue_code="INSERT_MISSING_COLUMNS",
                severity=Severity.HIGH,
                message=f"INSERT 缺少契约字段: {', '.join(missing)}",
                table_name=table_name,
                raw_value=",".join(signature),
            )
        )
    if extra:
        collector.add(
            ValidationIssue(
                issue_code="INSERT_EXTRA_COLUMNS",
                severity=Severity.HIGH,
                message=f"INSERT 包含契约外字段: {', '.join(extra)}",
                table_name=table_name,
                raw_value=",".join(signature),
            )
        )
    expected_order = tuple(column.name for column in table.columns)
    if set(signature) == set(expected_order) and signature != expected_order:
        collector.add(
            ValidationIssue(
                issue_code="INSERT_COLUMN_ORDER_DIFFERENCE",
                severity=Severity.LOW,
                message="INSERT 字段顺序与契约不同；已按字段名映射",
                table_name=table_name,
                raw_value=",".join(signature),
            )
        )


def _validate_observed_schema(
    observed: ObservedSchema,
    registry: SchemaRegistry,
    collector: _IssueCollector,
) -> None:
    observed_names = {table.name for table in observed.tables}
    expected_names = {table.name for table in registry.tables}
    for name in sorted(expected_names - observed_names):
        collector.add(
            ValidationIssue(
                issue_code="DDL_MISSING_TABLE",
                severity=Severity.CRITICAL,
                message=f"DDL 缺少契约表 {name}",
                table_name=name,
            )
        )
    for name in sorted(observed_names - expected_names):
        collector.add(
            ValidationIssue(
                issue_code="DDL_EXTRA_TABLE",
                severity=Severity.HIGH,
                message=f"DDL 包含契约外表 {name}",
                table_name=name,
            )
        )
    for contract_table in registry.tables:
        actual = observed.table(contract_table.name)
        if actual is None:
            continue
        if actual.schema_name and actual.schema_name != registry.schema_name:
            collector.add(
                ValidationIssue(
                    issue_code="DDL_SCHEMA_DIFFERENCE",
                    severity=Severity.CRITICAL,
                    message=f"DDL schema 为 {actual.schema_name}，契约为 {registry.schema_name}",
                    source_file=actual.source_file,
                    source_line=actual.source_line,
                    table_name=actual.name,
                )
            )
        actual_names = tuple(column.name for column in actual.columns)
        expected_names_ordered = tuple(column.name for column in contract_table.columns)
        actual_set = set(actual_names)
        for column in contract_table.columns:
            if column.name not in actual_set:
                if not column.required:
                    continue
                replaceable = any(
                    column.name in rule.replaces
                    and any(re.fullmatch(rule.pattern, name, re.IGNORECASE) for name in actual_names)
                    for rule in contract_table.dynamic_columns
                )
                if replaceable:
                    continue
                collector.add(
                    ValidationIssue(
                        issue_code="DDL_MISSING_COLUMN",
                        severity=Severity.CRITICAL,
                        message=f"DDL 缺少契约字段 {column.name}",
                        source_file=actual.source_file,
                        source_line=actual.source_line,
                        table_name=actual.name,
                        field_name=column.name,
                    )
                )
                continue
            observed_column = actual.column(column.name)
            assert observed_column is not None
            if observed_column.sql_type != column.sql_type:
                collector.add(
                    ValidationIssue(
                        issue_code="DDL_COLUMN_TYPE_DIFFERENCE",
                        severity=Severity.CRITICAL,
                        message=f"字段类型为 {observed_column.sql_type}，契约为 {column.sql_type}",
                        source_file=actual.source_file,
                        source_line=actual.source_line,
                        table_name=actual.name,
                        field_name=column.name,
                    )
                )
            if observed_column.nullable != column.nullable:
                collector.add(
                    ValidationIssue(
                        issue_code="DDL_NULLABILITY_DIFFERENCE",
                        severity=Severity.HIGH,
                        message=f"字段 nullable={observed_column.nullable}，契约为 {column.nullable}",
                        source_file=actual.source_file,
                        source_line=actual.source_line,
                        table_name=actual.name,
                        field_name=column.name,
                    )
                )
        extra = [name for name in actual_names if name not in set(expected_names_ordered)]
        for name in extra:
            if dynamic_rule_for_column(contract_table, name) is None:
                collector.add(
                    ValidationIssue(
                        issue_code="DDL_EXTRA_COLUMN",
                        severity=Severity.HIGH,
                        message=f"DDL 包含契约外字段 {name}",
                        source_file=actual.source_file,
                        source_line=actual.source_line,
                        table_name=actual.name,
                        field_name=name,
                    )
                )
        if set(actual_names) == set(expected_names_ordered) and actual_names != expected_names_ordered:
            collector.add(
                ValidationIssue(
                    issue_code="DDL_COLUMN_ORDER_DIFFERENCE",
                    severity=Severity.MEDIUM,
                    message="DDL 字段顺序与契约不同",
                    source_file=actual.source_file,
                    source_line=actual.source_line,
                    table_name=actual.name,
                )
            )
        expected_declared = {
            tuple(key.columns)
            for key in contract_table.keys
            if key.kind == "declared_primary"
        }
        actual_declared = {tuple(actual.declared_primary_key)} if actual.declared_primary_key else set()
        if expected_declared != actual_declared:
            collector.add(
                ValidationIssue(
                    issue_code="DDL_PRIMARY_KEY_DIFFERENCE",
                    severity=Severity.HIGH,
                    message=f"DDL 主键 {sorted(actual_declared)} 与契约 {sorted(expected_declared)} 不同",
                    source_file=actual.source_file,
                    source_line=actual.source_line,
                    table_name=actual.name,
                )
            )


def _build_reference_stats(
    registry: SchemaRegistry,
    indexed_values: dict[tuple[str, str], set[str]],
    reference_counts: dict[tuple[str, str, int], Counter[str]],
    reference_null_counts: Counter[tuple[str, str, int]],
    value_locations: dict[tuple[str, str, str], _Location],
    collector: _IssueCollector,
) -> tuple[ReferenceStat, ...]:
    stats: list[ReferenceStat] = []
    for table in registry.tables:
        for column in table.columns:
            for rule_index, rule in enumerate(column.references):
                key = (table.name, column.name, rule_index)
                counts = reference_counts.get(key, Counter())
                target_values: set[str] = set()
                for target in rule.targets:
                    target_values.update(indexed_values.get((target.table, target.column), set()))
                matched_rows = sum(count for value, count in counts.items() if value in target_values)
                orphan_counts = {
                    value: count for value, count in counts.items() if value not in target_values
                }
                orphan_rows = sum(orphan_counts.values())
                non_null_rows = sum(counts.values())
                null_rows = reference_null_counts.get(key, 0)
                severity = Severity.HIGH if rule.strength == "hard" else Severity.MEDIUM
                for value, occurrences in sorted(orphan_counts.items()):
                    location = value_locations.get((table.name, column.name, value))
                    collector.add(
                        ValidationIssue(
                            issue_code="ORPHAN_REFERENCE",
                            severity=severity,
                            message=(
                                f"值未匹配引用目标: "
                                + " 或 ".join(f"{target.table}.{target.column}" for target in rule.targets)
                            ),
                            source_file=location.source_file if location else None,
                            source_line=location.source_line if location else None,
                            table_name=table.name,
                            record_id=location.record_id if location else None,
                            field_name=column.name,
                            raw_value=_short(value),
                        ),
                        occurrences=occurrences,
                    )
                stats.append(
                    ReferenceStat(
                        source_table=table.name,
                        source_column=column.name,
                        targets=rule.targets,
                        total_row_count=non_null_rows + null_rows,
                        null_row_count=null_rows,
                        non_null_row_count=non_null_rows,
                        matched_row_count=matched_rows,
                        orphan_row_count=orphan_rows,
                        orphan_value_count=len(orphan_counts),
                        coverage=(matched_rows / non_null_rows) if non_null_rows else None,
                        orphan_value_samples=tuple(sorted(orphan_counts)[:10]),
                    )
                )
    return tuple(stats)


def _table_stats(
    accumulators: dict[str, _TableAccumulator],
    registry: SchemaRegistry,
    collector: _IssueCollector,
) -> tuple[TableInspectionStat, ...]:
    output: list[TableInspectionStat] = []
    for table_name in sorted(accumulators):
        accumulator = accumulators[table_name]
        contract = registry.table(table_name)
        key_stats: list[KeyStat] = []
        if contract is not None:
            for key in contract.keys:
                counts = accumulator.key_counts.get(key.name, Counter())
                duplicates = {value: count for value, count in counts.items() if count > 1}
                duplicate_rows = sum(count - 1 for count in duplicates.values())
                null_rows = accumulator.key_null_counts.get(key.name, 0)
                if null_rows:
                    collector.add(
                        ValidationIssue(
                            issue_code="NULL_KEY_VALUE",
                            severity=Severity.HIGH,
                            message=f"候选键 {key.name} 存在空值",
                            table_name=table_name,
                        ),
                        occurrences=null_rows,
                    )
                if key.validate_uniqueness:
                    for value, count in sorted(duplicates.items(), key=lambda item: str(item[0])):
                        collector.add(
                            ValidationIssue(
                                issue_code="DUPLICATE_KEY",
                                severity=Severity.HIGH,
                                message=f"键 {key.name} 的值重复，原始行未删除",
                                table_name=table_name,
                                record_id="|".join("NULL" if item is None else str(item) for item in value),
                                raw_value=_short(value),
                            ),
                            occurrences=count - 1,
                        )
                key_stats.append(
                    KeyStat(
                        key_name=key.name,
                        null_row_count=null_rows,
                        duplicate_row_count=duplicate_rows,
                        duplicate_value_count=len(duplicates),
                    )
                )
        output.append(
            TableInspectionStat(
                table_name=table_name,
                insert_count=accumulator.insert_count,
                    parsed_row_count=accumulator.parsed_row_count,
                failed_row_count=accumulator.failed_row_count,
                full_row_duplicate_count=accumulator.full_row_duplicate_count,
                column_signatures=tuple(sorted(accumulator.signatures)),
                null_counts=tuple(
                    CountByName(name=name, count=count)
                    for name, count in sorted(accumulator.null_counts.items())
                ),
                invalid_counts=tuple(
                    CountByName(name=name, count=count)
                    for name, count in sorted(accumulator.invalid_counts.items())
                ),
                key_stats=tuple(key_stats),
            )
        )
    return tuple(output)


def _inspect_sql_dataset(
    dataset_dir: str | Path,
    *,
    contract_path: str | Path | None = None,
    strict: bool = False,
    max_issue_samples: int = 1000,
    _parsed_data_sink: Callable[[_ParsedDataEvent], None] | None = None,
) -> InspectionResult:
    """Inspect SQL files without executing or modifying them."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")
    registry = load_schema_registry(contract_path)
    collector = _IssueCollector(max_samples=max_issue_samples)
    sql_files = sorted(
        (path for path in root.rglob("*.sql") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    )
    if not sql_files:
        collector.add(
            ValidationIssue(
                issue_code="NO_SQL_FILES",
                severity=Severity.CRITICAL,
                message="数据集目录内没有 SQL 文件",
            )
        )

    schema_files = [path for path in sql_files if path.name.lower() in {"schema.sql", "date.sql"}]
    if len(schema_files) != 1:
        collector.add(
            ValidationIssue(
                issue_code="SCHEMA_FILE_COUNT",
                severity=Severity.CRITICAL,
                message=f"预期一个 schema.sql（亦可使用 date.sql），实际为 {len(schema_files)} 个",
            )
        )

    observed_schema = ObservedSchema(schema_name="", tables=())
    file_manifests: list[FileManifest] = []
    table_row_counts: Counter[str] = Counter()
    accumulators: dict[str, _TableAccumulator] = {}
    indexed_values: dict[tuple[str, str], set[str]] = defaultdict(set)
    indexed_columns = {
        (target.table, target.column)
        for table in registry.tables
        for column in table.columns
        for rule in column.references
        for target in rule.targets
    }
    reference_counts: dict[tuple[str, str, int], Counter[str]] = defaultdict(Counter)
    reference_null_counts: Counter[tuple[str, str, int]] = Counter()
    value_locations: dict[tuple[str, str, str], _Location] = {}
    table_source_files: dict[str, set[str]] = defaultdict(set)
    file_hashes: list[tuple[str, int, str]] = []

    for path in sql_files:
        relative = path.relative_to(root).as_posix()
        role = "schema" if path.name.lower() in {"schema.sql", "date.sql"} else "data"
        size = path.stat().st_size
        descriptor = file_descriptor(path)
        file_hashes.append((relative, size, descriptor))
        try:
            encoding = detect_encoding(path)
        except UnicodeError as error:
            collector.add(
                ValidationIssue(
                    issue_code="UNSUPPORTED_ENCODING",
                    severity=Severity.CRITICAL,
                    message=str(error),
                    source_file=relative,
                )
            )
            file_manifests.append(
                FileManifest(
                    relative_path=relative,
                    role=role,
                    size_bytes=size,
                    sha256=descriptor,
                    encoding="unknown",
                    statement_count=0,
                    create_table_count=0,
                    insert_count=0,
                    parse_error_count=1,
                    parsed_insert_count=0,
                    failed_insert_count=0,
                    tables=(),
                    column_signature_count=0,
                )
            )
            continue

        scan = _FileScan(role=role, encoding=encoding)
        try:
            if role == "schema":
                statements = tuple(iter_sql_statements(path, encoding))
                scan.statement_count = len(statements)
                scan.create_table_count = sum(is_create_table(item) for item in statements)
                observed = parse_observed_schema(statements, source_file=relative)
                if observed_schema.tables:
                    collector.add(
                        ValidationIssue(
                            issue_code="MULTIPLE_DDL_SCHEMAS",
                            severity=Severity.CRITICAL,
                            message="检测到多个 DDL 结构文件",
                            source_file=relative,
                        )
                    )
                else:
                    observed_schema = observed
                scan.tables.update(table.name for table in observed.tables)
            else:
                expected_table = (
                    path.stem[len("EQUIP_") :].upper()
                    if path.stem.upper().startswith("EQUIP_")
                    else None
                )
                for statement_index, statement in enumerate(
                    iter_sql_statements(path, encoding), start=1
                ):
                    scan.statement_count += 1
                    if not is_insert(statement):
                        collector.add(
                            ValidationIssue(
                                issue_code="UNEXPECTED_DATA_STATEMENT",
                                severity=Severity.MEDIUM,
                                message="数据文件中出现非 INSERT 语句",
                                source_file=relative,
                                source_line=statement.start_line,
                            )
                        )
                        continue
                    scan.insert_count += 1
                    try:
                        record = parse_insert(statement)
                    except SqlParseError as error:
                        scan.parse_error_count += 1
                        scan.failed_insert_count += 1
                        target = parse_insert_target(statement)
                        target_table = target[1] if target else None
                        if target_table:
                            scan.tables.add(target_table)
                            table_source_files[target_table].add(relative)
                            accumulator = accumulators.setdefault(
                                target_table, _TableAccumulator(target_table)
                            )
                            accumulator.insert_count += 1
                            accumulator.failed_row_count += 1
                        collector.add(
                            ValidationIssue(
                                issue_code="INSERT_PARSE_ERROR",
                                severity=Severity.CRITICAL,
                                message=str(error),
                                source_file=relative,
                                source_line=statement.start_line,
                                table_name=target_table,
                                raw_value=_short(statement.text),
                            )
                        )
                        if _parsed_data_sink is not None:
                            _parsed_data_sink(
                                _ParsedDataEvent(
                                    source_file=relative,
                                    statement_index=statement_index,
                                    source_line=statement.start_line,
                                    source_end_line=statement.end_line,
                                    raw_statement=statement.text,
                                    record=None,
                                    error_message=str(error),
                                    target_table=target_table,
                                )
                            )
                        continue
                    if _parsed_data_sink is not None:
                        _parsed_data_sink(
                            _ParsedDataEvent(
                                source_file=relative,
                                statement_index=statement_index,
                                source_line=statement.start_line,
                                source_end_line=statement.end_line,
                                raw_statement=statement.text,
                                record=record,
                                error_message=None,
                                target_table=record.table_name,
                            )
                        )
                    scan.parsed_insert_count += 1
                    scan.tables.add(record.table_name)
                    scan.signatures.add(record.columns)
                    table_source_files[record.table_name].add(relative)
                    table_row_counts[record.table_name] += 1
                    accumulator = accumulators.setdefault(
                        record.table_name, _TableAccumulator(record.table_name)
                    )
                    _validate_record(
                        record,
                        accumulator,
                        registry,
                        collector,
                        relative,
                        indexed_values,
                        reference_counts,
                        reference_null_counts,
                        value_locations,
                        indexed_columns,
                    )
                    if expected_table and record.table_name != expected_table:
                        collector.add(
                            ValidationIssue(
                                issue_code="FILE_TABLE_NAME_MISMATCH",
                                severity=Severity.HIGH,
                                message=f"文件名指向 {expected_table}，INSERT 实际写入 {record.table_name}",
                                source_file=relative,
                                source_line=record.source_line,
                                table_name=record.table_name,
                            )
                        )
        except (SqlParseError, UnicodeError) as error:
            scan.parse_error_count += 1
            collector.add(
                ValidationIssue(
                    issue_code="FILE_PARSE_ERROR",
                    severity=Severity.CRITICAL,
                    message=str(error),
                    source_file=relative,
                )
            )
            if role == "data" and _parsed_data_sink is not None:
                _parsed_data_sink(
                    _ParsedDataEvent(
                        source_file=relative,
                        statement_index=None,
                        source_line=None,
                        source_end_line=None,
                        raw_statement=None,
                        record=None,
                        error_message=str(error),
                        target_table=None,
                    )
                )

        file_manifests.append(
            FileManifest(
                relative_path=relative,
                role=role,
                size_bytes=size,
                sha256=descriptor,
                encoding=encoding,
                statement_count=scan.statement_count,
                create_table_count=scan.create_table_count,
                insert_count=scan.insert_count,
                parsed_insert_count=scan.parsed_insert_count,
                failed_insert_count=scan.failed_insert_count,
                parse_error_count=scan.parse_error_count,
                tables=tuple(sorted(scan.tables)),
                column_signature_count=len(scan.signatures),
            )
        )

    _validate_observed_schema(observed_schema, registry, collector)
    for table_name, accumulator in accumulators.items():
        for signature in sorted(accumulator.signatures):
            _validate_signature(table_name, signature, registry, collector)

    expected_tables = {table.name for table in registry.tables}
    actual_data_tables = set(table_row_counts)
    # A declared table can be empty; user models need not contain measurements.
    for table_name, sources in sorted(table_source_files.items()):
        if len(sources) > 1:
            collector.add(
                ValidationIssue(
                    issue_code="MULTIPLE_TABLE_SOURCE_FILES",
                    severity=Severity.MEDIUM,
                    message=f"表 {table_name} 的数据来自多个文件: {', '.join(sorted(sources))}",
                    table_name=table_name,
                )
            )

    table_stats = _table_stats(accumulators, registry, collector)
    reference_stats = _build_reference_stats(
        registry,
        indexed_values,
        reference_counts,
        reference_null_counts,
        value_locations,
        collector,
    )

    dataset_fingerprint = tree_descriptor((("sql", root),))

    manifest = DatasetManifest(
        manifest_version=MANIFEST_VERSION,
        contract_version=registry.contract_version,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset_root=str(root),
        dataset_fingerprint=dataset_fingerprint,
        file_count=len(file_manifests),
        schema_file_count=sum(item.role == "schema" for item in file_manifests),
        data_file_count=sum(item.role == "data" for item in file_manifests),
        table_count=len(table_row_counts),
        total_insert_count=sum(item.insert_count for item in file_manifests),
        parsed_row_count=sum(item.parsed_insert_count for item in file_manifests),
        failed_insert_count=sum(item.failed_insert_count for item in file_manifests),
        total_size_bytes=sum(item.size_bytes for item in file_manifests),
        files=tuple(file_manifests),
        table_row_counts=tuple(
            TableRowCount(table_name=name, row_count=count)
            for name, count in sorted(table_row_counts.items())
        ),
    )
    critical_count = collector.by_severity[Severity.CRITICAL]
    report = ValidationReport(
        can_proceed=critical_count == 0,
        critical_count=critical_count,
        high_count=collector.by_severity[Severity.HIGH],
        medium_count=collector.by_severity[Severity.MEDIUM],
        low_count=collector.by_severity[Severity.LOW],
        issue_counts=tuple(
            IssueCount(name=name, count=count)
            for name, count in sorted(collector.by_code.items())
        ),
        sampled_issues=tuple(collector.samples),
        suppressed_issue_count=max(collector.total_occurrences - len(collector.samples), 0),
        table_stats=table_stats,
        reference_stats=reference_stats,
    )
    result = InspectionResult(
        manifest=manifest,
        schema_registry=registry,
        observed_schema=observed_schema,
        report=report,
    )
    if strict and not result.ok:
        raise DatasetValidationError(result)
    return result


def inspect_sql_dataset(
    dataset_dir: str | Path,
    *,
    contract_path: str | Path | None = None,
    strict: bool = False,
    max_issue_samples: int = 1000,
) -> InspectionResult:
    """Inspect SQL files without executing or modifying them."""

    return _inspect_sql_dataset(
        dataset_dir,
        contract_path=contract_path,
        strict=strict,
        max_issue_samples=max_issue_samples,
    )


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_inspection_result(
    result: InspectionResult,
    output_dir: str | Path,
    *,
    dataset_dir: str | Path | None = None,
) -> tuple[Path, ...]:
    """Write stable JSON artifacts outside the read-only dataset directory."""
    output = Path(output_dir).resolve()
    dataset = Path(dataset_dir).resolve() if dataset_dir is not None else Path(result.manifest.dataset_root)
    if _is_within(output, dataset):
        raise ValueError("inspection output directory must not be inside dataset directory")
    files = (
        output / "dataset_manifest.json",
        output / "schema_registry.json",
        output / "observed_schema.json",
        output / "inspection_report.json",
    )
    payloads: Iterable[object] = (
        result.manifest.to_dict(),
        result.schema_registry.to_dict(),
        result.observed_schema.to_dict(),
        result.report.to_dict(),
    )
    for path, payload in zip(files, payloads, strict=True):
        _write_json_atomic(path, payload)
    return files
