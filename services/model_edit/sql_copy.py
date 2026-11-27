"""Editable logical-row workspace that writes a new SQL dataset copy.

The service keeps :class:`grid_model.ProjectContext` as the immutable source
snapshot.  Callers edit ordinary row dictionaries in ``tables``; source SQL is
read only and is copied only after the complete change set has been validated.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from grid_runtime.paths import application_root, resource_path, is_compiled
import shutil
import tempfile
from types import MappingProxyType
from typing import TypeAlias

from grid_model import ProjectContext
from grid_model.sql_parser import SqlStatement, iter_sql_statements, parse_insert


SqlScalar: TypeAlias = str | None


class SqlWorkspaceError(ValueError):
    """The edited rows cannot be materialized as one controlled SQL copy."""


class _EditableRow(dict[str, SqlScalar]):
    """A public row dictionary with private source-row identity."""

    def __init__(
        self,
        values: Mapping[str, SqlScalar],
        *,
        origin_id: str,
        origin_table: str,
        source_marker: object,
    ) -> None:
        super().__init__(values)
        self.origin_id = origin_id
        self.origin_table = origin_table
        self.source_marker = source_marker


@dataclass(frozen=True)
class _PhysicalRow:
    row_id: str
    table: str
    schema: str
    source_file: str
    statement_index: int
    columns: tuple[str, ...]
    values: tuple[SqlScalar, ...]

    def mapping(self) -> dict[str, SqlScalar]:
        return dict(zip(self.columns, self.values, strict=True))


@dataclass(frozen=True)
class _OriginalRow:
    origin_id: str
    table: str
    values: tuple[tuple[str, SqlScalar], ...]
    physical_rows: tuple[_PhysicalRow, ...]

    def mapping(self) -> dict[str, SqlScalar]:
        return dict(self.values)


@dataclass(frozen=True)
class _PendingChange:
    kind: str
    table: str
    before: dict[str, SqlScalar] | None
    after: dict[str, SqlScalar] | None
    original: _OriginalRow | None

    def serialized(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "table": self.table,
            "before": dict(self.before) if self.before is not None else None,
            "after": dict(self.after) if self.after is not None else None,
        }


class SqlWorkspace:
    """A mutable logical-row view over one immutable ``ProjectContext``.

    ``tables`` maps uppercase table names to lists of complete, uppercase-column
    row dictionaries.  Existing rows may be edited in place, new complete rows
    may be appended, and rows may be deleted from a list.  Values remain SQL
    source scalars (``str`` or ``None``), including identifiers with leading
    zeroes.
    """

    def __init__(self, context: ProjectContext) -> None:
        if not isinstance(context, ProjectContext):
            raise TypeError("context must be an grid_model.ProjectContext")
        context.validate_consistency()
        self.context = context
        self._source_root = Path(context.metadata.dataset_root).resolve()
        if not self._source_root.is_dir():
            raise FileNotFoundError(f"SQL source directory does not exist: {self._source_root}")
        self._source_marker = object()
        raw_columns = {
            table.name: table.column_names for table in context.raw_tables.tables
        }
        observed_columns = {
            table.name: tuple(column.name for column in table.columns)
            for table in context.observed_schema.tables
        }
        self._columns = {**observed_columns, **raw_columns}
        self.columns: Mapping[str, tuple[str, ...]] = MappingProxyType(
            dict(self._columns)
        )
        raw_schemas = {
            table.name: table.schema_name for table in context.raw_tables.tables
        }
        observed_schemas = {
            table.name: table.schema_name for table in context.observed_schema.tables
        }
        self._schemas = {**observed_schemas, **raw_schemas}
        raw_source_files = {
            table.name: tuple(path.replace("\\", "/") for path in table.source_files)
            for table in context.raw_tables.tables
        }
        self._encodings = {
            item.relative_path.replace("\\", "/"): item.encoding
            for item in context.manifest.files
        }
        self._source_files = {
            table: raw_source_files.get(table) or self._infer_empty_table_files(table)
            for table in self._columns
        }
        self._key_columns = self._build_key_columns()
        originals = self._build_original_rows()
        self._original_by_id = {row.origin_id: row for row in originals}
        self._originals_by_table: dict[str, list[_OriginalRow]] = {
            table: [] for table in self._columns
        }
        for row in originals:
            self._originals_by_table[row.table].append(row)
        self.tables: dict[str, list[dict[str, SqlScalar]]] = {
            table: [self._editable(row) for row in rows]
            for table, rows in self._originals_by_table.items()
        }

    def clone(self) -> "SqlWorkspace":
        """Return an independent editable workspace with the same source snapshot."""

        clone = type(self)(self.context)
        clone.tables = {}
        for table, rows in self.tables.items():
            copied: list[dict[str, SqlScalar]] = []
            for row in rows:
                if isinstance(row, _EditableRow) and row.source_marker is self._source_marker:
                    copied.append(
                        _EditableRow(
                            row,
                            origin_id=row.origin_id,
                            origin_table=row.origin_table,
                            source_marker=clone._source_marker,
                        )
                    )
                else:
                    copied.append(dict(row))
            clone.tables[table] = copied
        return clone

    copy = clone

    def snapshot(self):
        """Small history entry: one shared immutable context plus row deltas."""
        return (self.context, self.changes())

    @classmethod
    def from_snapshot(cls, snapshot):
        context, changes = snapshot
        result = cls(context)
        by_table = {}
        for change in changes:
            table = change['table']
            if table not in by_table:
                by_table[table] = {tuple(sorted(row.items())): row for row in result.tables[table]}
            if change['before'] is None:
                result.tables[table].append(dict(change['after']))
                continue
            key = tuple(sorted(change['before'].items()))
            row = by_table[table].get(key)
            if row is None:
                raise SqlWorkspaceError('撤销快照的源记录无法定位')
            if change['after'] is None:
                result.tables[table] = [item for item in result.tables[table] if item is not row]
            else:
                row.clear()
                row.update(change['after'])
        result.changes()
        return result

    def __copy__(self) -> "SqlWorkspace":
        return self.clone()

    def changes(self) -> list[dict[str, object]]:
        """Return the validated, deterministic insert/update/delete row changes."""

        return [change.serialized() for change in self._collect_changes()]

    def write_copy(self, target_dir: str | Path) -> Path:
        """Atomically write the edited model to a new dataset directory.

        Every affected physical INSERT is checked against the source snapshot.
        Deletes are represented by omitting INSERT statements from the derived
        dump; executable DELETE statements are never generated.
        """

        target = Path(target_dir).resolve()
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"SQL copy target already exists: {target}")
        if target == self._source_root or self._source_root in target.parents:
            raise SqlWorkspaceError("SQL copy target must be outside the raw source directory")

        protected=(application_root()/'dataset').resolve()
        if target==protected or protected in target.parents:
            raise SqlWorkspaceError('原始数据目录不可写')

        pending = self._collect_changes()
        # The first check happens against the actual source before any output is
        # created, so stale/conflicting edits cannot leave a target directory.
        self._check_source_preconditions(self._source_root, pending)

        target.parent.mkdir(parents=True, exist_ok=True)
        working = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        try:
            shutil.copytree(
                self._source_root,
                working,
                dirs_exist_ok=True,
                copy_function=shutil.copy2,
            )
            # Recheck the copied statements to cover a source-file change during
            # the copy itself without introducing a hash or comparison gate.
            self._check_source_preconditions(working, pending)
            self._apply_changes(working, pending)
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"SQL copy target already exists: {target}")
            working.replace(target)
        except Exception:
            if working.exists():
                shutil.rmtree(working)
            raise
        return target

    def _editable(self, original: _OriginalRow) -> _EditableRow:
        return _EditableRow(
            original.mapping(),
            origin_id=original.origin_id,
            origin_table=original.table,
            source_marker=self._source_marker,
        )

    def _build_key_columns(self) -> dict[str, tuple[str, ...]]:
        output: dict[str, tuple[str, ...]] = {}
        for table_name in self._columns:
            contract = self.context.schema_registry.table(table_name)
            if contract is None or not contract.keys:
                output[table_name] = ()
                continue
            declared = next(
                (key for key in contract.keys if key.kind == "declared_primary"),
                None,
            )
            unique = next(
                (key for key in contract.keys if key.validate_uniqueness),
                None,
            )
            selected = declared or unique or contract.keys[0]
            output[table_name] = selected.columns
        return output

    def _build_original_rows(self) -> tuple[_OriginalRow, ...]:
        physical_by_id: dict[str, _PhysicalRow] = {}
        duplicate_of: dict[str, str | None] = {}
        for raw_table in self.context.raw_tables.tables:
            for row in raw_table.iter_rows():
                provenance = row.provenance
                physical_by_id[provenance.row_id] = _PhysicalRow(
                    row_id=provenance.row_id,
                    table=raw_table.name,
                    schema=raw_table.schema_name,
                    source_file=provenance.source_file.replace("\\", "/"),
                    statement_index=provenance.source_statement_index,
                    columns=row.column_names,
                    values=row.values,
                )
                duplicate_of[provenance.row_id] = provenance.duplicate_of_row_id

        physical_groups: dict[str, list[_PhysicalRow]] = {}
        owner_by_physical: dict[str, str] = {}
        order: list[str] = []
        for canonical_table in self.context.tables.tables:
            for row in canonical_table.iter_rows():
                # The canonical public table retains ordinary full-row raw
                # duplicates.  They are physical instances of the first row in
                # the editor and must all follow one logical edit.
                if duplicate_of.get(row.raw_row_id) is not None:
                    continue
                physical = physical_by_id.get(row.raw_row_id)
                if physical is None:
                    raise SqlWorkspaceError(
                        f"canonical row has no raw source: {row.raw_row_id}"
                    )
                physical_groups[row.raw_row_id] = [physical]
                owner_by_physical[row.raw_row_id] = row.raw_row_id
                order.append(row.raw_row_id)

        for row_id, physical in physical_by_id.items():
            if row_id in owner_by_physical:
                continue
            owner_id = duplicate_of.get(row_id)
            owner = owner_by_physical.get(owner_id or "")
            if owner is None:
                raise SqlWorkspaceError(
                    f"canonical logical row cannot trace raw row: {row_id}"
                )
            baseline = physical_groups[owner][0]
            if physical.columns != baseline.columns or physical.values != baseline.values:
                raise SqlWorkspaceError(
                    f"duplicate physical rows disagree for logical row: {owner}"
                )
            physical_groups[owner].append(physical)
            owner_by_physical[row_id] = owner

        return tuple(
            _OriginalRow(
                origin_id=origin_id,
                table=physical_groups[origin_id][0].table,
                values=tuple(physical_groups[origin_id][0].mapping().items()),
                physical_rows=tuple(physical_groups[origin_id]),
            )
            for origin_id in order
        )

    def _infer_empty_table_files(self, table: str) -> tuple[str, ...]:
        expected_stems = {table.upper(), f"EQUIP_{table}".upper()}
        return tuple(
            relative
            for relative in self._encodings
            if PurePosixPath(relative).suffix.lower() == ".sql"
            and PurePosixPath(relative).name.lower() != "date.sql"
            and PurePosixPath(relative).stem.upper() in expected_stems
        )

    def _collect_changes(self) -> tuple[_PendingChange, ...]:
        if set(self.tables) != set(self._columns):
            missing = sorted(set(self._columns) - set(self.tables))
            extra = sorted(set(self.tables) - set(self._columns))
            raise SqlWorkspaceError(
                f"workspace table set changed; missing={missing}, extra={extra}"
            )

        seen_origins: set[str] = set()
        current_by_table: dict[str, list[tuple[dict[str, SqlScalar], str | None]]] = {}
        pending: list[_PendingChange] = []
        changed_origins: set[str] = set()
        inserted_rows: list[tuple[str, dict[str, SqlScalar]]] = []

        for table in sorted(self.tables):
            rows = self.tables[table]
            if not isinstance(rows, list):
                raise SqlWorkspaceError(f"workspace table {table} must contain a list")
            current_by_table[table] = []
            for row in rows:
                normalized = self._validate_row(table, row)
                origin_id: str | None = None
                if isinstance(row, _EditableRow):
                    if row.source_marker is not self._source_marker:
                        raise SqlWorkspaceError("row belongs to a different SQL workspace")
                    if row.origin_table != table:
                        raise SqlWorkspaceError(
                            f"source row {row.origin_id} was moved to table {table}"
                        )
                    origin_id = row.origin_id
                    if origin_id not in self._original_by_id:
                        raise SqlWorkspaceError(f"unknown source row identity: {origin_id}")
                    if origin_id in seen_origins:
                        raise SqlWorkspaceError(f"source row appears more than once: {origin_id}")
                    seen_origins.add(origin_id)
                    original = self._original_by_id[origin_id]
                    before = original.mapping()
                    if normalized != before:
                        pending.append(
                            _PendingChange("update", table, before, normalized, original)
                        )
                        changed_origins.add(origin_id)
                else:
                    pending.append(_PendingChange("insert", table, None, normalized, None))
                    inserted_rows.append((table, normalized))
                current_by_table[table].append((normalized, origin_id))

        for table in sorted(self._originals_by_table):
            for original in self._originals_by_table[table]:
                if original.origin_id not in seen_origins:
                    pending.append(
                        _PendingChange(
                            "delete", table, original.mapping(), None, original
                        )
                    )
                    changed_origins.add(original.origin_id)

        self._validate_logical_ids(
            current_by_table,
            changed_origins=changed_origins,
            inserted_rows=inserted_rows,
        )
        return tuple(pending)

    def _validate_row(
        self,
        table: str,
        row: Mapping[str, object],
    ) -> dict[str, SqlScalar]:
        if not isinstance(row, Mapping):
            raise SqlWorkspaceError(f"row in {table} must be a mapping")
        expected = self._columns[table]
        names = tuple(row)
        if set(names) != set(expected) or any(name != str(name).upper() for name in names):
            missing = sorted(set(expected) - set(names))
            extra = sorted(set(names) - set(expected))
            raise SqlWorkspaceError(
                f"row columns do not match {table}; missing={missing}, extra={extra}"
            )
        normalized: dict[str, SqlScalar] = {}
        for name in expected:
            value = row[name]
            if value is not None and not isinstance(value, str):
                raise SqlWorkspaceError(
                    f"{table}.{name} must be str or None, got {type(value).__name__}"
                )
            normalized[name] = value
        return normalized

    def _logical_id(self, table: str, row: Mapping[str, SqlScalar]) -> tuple[SqlScalar, ...]:
        columns = self._key_columns[table]
        if not columns:
            raise SqlWorkspaceError(f"table {table} has no logical key contract")
        logical_id = tuple(row[name] for name in columns)
        if any(value is None or value == "" for value in logical_id):
            raise SqlWorkspaceError(
                f"touched row in {table} has an empty logical ID ({', '.join(columns)})"
            )
        return logical_id

    def _validate_logical_ids(
        self,
        current_by_table: Mapping[
            str, list[tuple[dict[str, SqlScalar], str | None]]
        ],
        *,
        changed_origins: set[str],
        inserted_rows: list[tuple[str, dict[str, SqlScalar]]],
    ) -> None:
        before_counts: dict[str, Counter[tuple[SqlScalar, ...]]] = {}
        for table, originals in self._originals_by_table.items():
            if not self._key_columns[table]:
                continue
            before_counts[table] = Counter(
                tuple(original.mapping()[name] for name in self._key_columns[table])
                for original in originals
            )

        after_counts: dict[str, Counter[tuple[SqlScalar, ...]]] = {}
        for table, rows in current_by_table.items():
            if not self._key_columns[table]:
                continue
            after_counts[table] = Counter(
                tuple(row[name] for name in self._key_columns[table]) for row, _ in rows
            )

        for origin_id in changed_origins:
            original = self._original_by_id[origin_id]
            before_id = self._logical_id(original.table, original.mapping())
            if before_counts[original.table][before_id] != 1:
                raise SqlWorkspaceError(
                    f"touched logical ID is not unique in source: "
                    f"{original.table}{before_id}"
                )

        for table, rows in current_by_table.items():
            for row, origin_id in rows:
                if origin_id not in changed_origins and origin_id is not None:
                    continue
                after_id = self._logical_id(table, row)
                if after_counts[table][after_id] != 1:
                    raise SqlWorkspaceError(
                        f"touched logical ID is not unique after editing: {table}{after_id}"
                    )

        # Ensure keyless tables fail even when their only change is an insertion.
        for table, row in inserted_rows:
            self._logical_id(table, row)

    def _check_source_preconditions(
        self,
        root: Path,
        pending: tuple[_PendingChange, ...],
    ) -> None:
        touched = [change for change in pending if change.original is not None]
        by_file: dict[str, list[_PhysicalRow]] = {}
        for change in touched:
            assert change.original is not None
            for physical in change.original.physical_rows:
                by_file.setdefault(physical.source_file, []).append(physical)

        for relative, physical_rows in by_file.items():
            path = self._resolved_source_file(root, relative)
            encoding = self._encodings.get(relative)
            if encoding is None:
                raise SqlWorkspaceError(f"source encoding is not registered: {relative}")
            statements = tuple(iter_sql_statements(path, encoding))
            for physical in physical_rows:
                index = physical.statement_index - 1
                if index < 0 or index >= len(statements):
                    raise SqlWorkspaceError(
                        f"source statement position changed: {physical.row_id}"
                    )
                record = parse_insert(statements[index])
                if (
                    record.table_name != physical.table
                    or record.schema_name != physical.schema
                    or record.columns != physical.columns
                    or record.values != physical.values
                ):
                    raise SqlWorkspaceError(
                        f"source row no longer matches its before precondition: {physical.row_id}"
                    )

    def _apply_changes(
        self,
        root: Path,
        pending: tuple[_PendingChange, ...],
    ) -> None:
        replacements: dict[str, list[tuple[int, str]]] = {}
        additions: dict[str, list[str]] = {}
        for change in pending:
            if change.original is not None:
                replacement = (
                    ""
                    if change.kind == "delete"
                    else self._render_insert(change.table, change.after or {})
                )
                for physical in change.original.physical_rows:
                    replacements.setdefault(physical.source_file, []).append(
                        (physical.statement_index, replacement)
                    )
                continue

            source_file = self._insertion_file(change.table)
            additions.setdefault(source_file, []).append(
                self._render_insert(change.table, change.after or {})
            )

        for relative in sorted(set(replacements) | set(additions)):
            path = self._resolved_source_file(root, relative)
            encoding = self._encodings.get(relative)
            if encoding is None:
                raise SqlWorkspaceError(f"source encoding is not registered: {relative}")
            text = self._read_text_exact(path, encoding)
            spans = _statement_spans(text)
            edits: list[tuple[int, int, str]] = []
            for statement_index, replacement in replacements.get(relative, ()):
                index = statement_index - 1
                if index < 0 or index >= len(spans):
                    raise SqlWorkspaceError(
                        f"copied statement position changed: {relative}#{statement_index}"
                    )
                start, end = spans[index]
                edits.append((start, end, replacement))
            for start, end, replacement in sorted(edits, reverse=True):
                text = text[:start] + replacement + text[end:]

            rows = additions.get(relative, ())
            if rows:
                newline = "\r\n" if "\r\n" in text else "\n"
                if text and not text.endswith(("\r", "\n")):
                    text += newline
                text += newline.join(rows) + newline
            self._write_text_exact(path, text, encoding)

    def _insertion_file(self, table: str) -> str:
        candidates = tuple(dict.fromkeys(self._source_files[table]))
        if len(candidates) != 1:
            raise SqlWorkspaceError(
                f"table {table} has {len(candidates)} physical source files; "
                "cannot select one insertion target"
            )
        relative = candidates[0]
        if relative not in self._encodings:
            raise SqlWorkspaceError(f"source encoding is not registered: {relative}")
        return relative

    def _render_insert(
        self,
        table: str,
        values: Mapping[str, SqlScalar],
    ) -> str:
        columns = self._columns[table]
        schema = self._schemas[table]
        target = f'"{schema}"."{table}"' if schema else f'"{table}"'
        column_sql = ",".join(f'"{name}"' for name in columns)
        value_sql = ",".join(_quote(values[name]) for name in columns)
        return f"INSERT INTO {target}({column_sql}) VALUES({value_sql});"

    @staticmethod
    def _read_text_exact(path: Path, encoding: str) -> str:
        with path.open("r", encoding=encoding, errors="strict", newline="") as stream:
            return stream.read()

    @staticmethod
    def _write_text_exact(path: Path, text: str, encoding: str) -> None:
        with path.open("w", encoding=encoding, errors="strict", newline="") as stream:
            stream.write(text)

    @staticmethod
    def _resolved_source_file(root: Path, relative: str) -> Path:
        pure = PurePosixPath(relative)
        if pure.is_absolute() or not pure.parts or ".." in pure.parts:
            raise SqlWorkspaceError(f"invalid SQL source path: {relative}")
        path = (root / pure).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            raise SqlWorkspaceError(f"SQL source file is missing or outside root: {relative}")
        return path


def _quote(value: SqlScalar) -> str:
    if value is None:
        return "NULL"
    return "'" + value.replace("'", "''") + "'"


def _statement_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return spans matching ``iter_sql_statements`` without normalizing text."""

    spans: list[tuple[int, int]] = []
    start: int | None = None
    in_single = False
    in_double = False
    in_block_comment = False
    in_line_comment = False
    index = 0
    while index < len(text):
        char = text[index]
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if in_line_comment:
            if char in "\r\n":
                in_line_comment = False
            index += 1
            continue
        if in_block_comment:
            if char == "*" and nxt == "/":
                in_block_comment = False
                index += 2
            else:
                index += 1
            continue
        if not in_single and not in_double:
            if char == "-" and nxt == "-":
                in_line_comment = True
                index += 2
                continue
            if char == "/" and nxt == "*":
                in_block_comment = True
                index += 2
                continue
        if start is None and not char.isspace():
            start = index
        if char == "'" and not in_double:
            if in_single and nxt == "'":
                index += 2
                continue
            in_single = not in_single
            index += 1
            continue
        if char == '"' and not in_single:
            if in_double and nxt == '"':
                index += 2
                continue
            in_double = not in_double
            index += 1
            continue
        if char == ";" and not in_single and not in_double:
            if start is not None:
                spans.append((start, index + 1))
            start = None
        index += 1
    if start is not None:
        spans.append((start, len(text)))
    return tuple(spans)


__all__ = ["SqlWorkspace", "SqlWorkspaceError"]
