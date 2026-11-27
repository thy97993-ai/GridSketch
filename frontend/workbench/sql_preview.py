"""Read-only, text-preserving SQL structure and INSERT preview support."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt


MAX_CACHED_ROWS = 100_000
UNKNOWN_TYPE = "未提供"


class SqlPreviewCancelled(Exception):
    """Raised when a caller cancels a text parse."""


@dataclass(frozen=True)
class PreviewRow:
    values: tuple[str | None, ...]
    start_line: int
    end_line: int
    statement_index: int
    source_path: str | None = None


@dataclass
class PreviewTable:
    schema_name: str
    name: str
    columns: list[str] = field(default_factory=list)
    rows: list[PreviewRow] = field(default_factory=list)
    column_types: dict[str, str] = field(default_factory=dict)
    column_comments: dict[str, str] = field(default_factory=dict)
    column_nullable: dict[str, bool | None] = field(default_factory=dict)
    comment: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    statement_index: int | None = None
    total_rows: int = 0

    @property
    def key(self) -> str:
        return f"{self.schema_name}.{self.name}" if self.schema_name else self.name

    @property
    def cached_row_count(self) -> int:
        return len(self.rows)


@dataclass
class SqlPreview:
    tables: dict[str, PreviewTable] = field(default_factory=dict)
    unsupported_count: int = 0
    statement_count: int = 0
    warnings: list[str] = field(default_factory=list)
    source_path: str | None = None
    total_rows: int = 0
    cached_rows: int = 0
    delete_statement_count: int = 0

    @property
    def cache_truncated(self) -> bool:
        return self.cached_rows < self.total_rows


@dataclass(frozen=True)
class _Statement:
    text: str
    start_line: int
    end_line: int
    index: int


@dataclass(frozen=True)
class _PendingRow:
    columns: tuple[str, ...]
    values: tuple[str | None, ...]
    start_line: int
    end_line: int
    statement_index: int


_IDENTIFIER = r'(?:"(?:[^"]|"")*"|[A-Za-z_][\w$#]*)'
_TARGET = rf"{_IDENTIFIER}(?:\s*\.\s*{_IDENTIFIER})?"
_INSERT_RE = re.compile(
    rf"^\s*INSERT\s+INTO\s+(?P<target>{_TARGET})\s*"
    r"\((?P<columns>.*?)\)\s*VALUES\s*\((?P<values>.*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_RE = re.compile(
    rf"^\s*CREATE\s+TABLE\s+(?P<target>{_TARGET})\s*\(",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_TABLE_RE = re.compile(
    rf"^\s*COMMENT\s+ON\s+TABLE\s+(?P<target>{_TARGET})\s+IS\s+(?P<value>N?'.*')\s*$",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_COLUMN_RE = re.compile(
    rf"^\s*COMMENT\s+ON\s+COLUMN\s+"
    rf"(?P<target>{_IDENTIFIER}\s*\.\s*{_IDENTIFIER}\s*\.\s*{_IDENTIFIER})"
    r"\s+IS\s+(?P<value>N?'.*')\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _is_cancelled(cancel) -> bool:
    if cancel is None:
        return False
    if callable(cancel):
        return bool(cancel())
    checker = getattr(cancel, "is_set", None)
    return bool(checker()) if checker else bool(cancel)


def _check_cancel(cancel) -> None:
    if _is_cancelled(cancel):
        raise SqlPreviewCancelled("SQL 预览已取消")


def _report(progress, current: int, total: int) -> None:
    if progress is not None:
        progress(current, total)


def _scan_statements(
    text: str, cancel=None, progress=None, warnings: list[str] | None = None
) -> Iterator[_Statement]:
    """Split statements without treating quoted/comment semicolons as delimiters."""
    buffer: list[str] = []
    start_line: int | None = None
    line = 1
    offset = 0
    statement_index = 0
    state = "normal"
    total = len(text)
    next_progress = 0

    while offset < total:
        if offset >= next_progress:
            _check_cancel(cancel)
            _report(progress, offset, total)
            next_progress = offset + 131_072

        char = text[offset]
        nxt = text[offset + 1] if offset + 1 < total else ""

        if state == "line_comment":
            if char == "\n":
                buffer.append(char)
                line += 1
                state = "normal"
            offset += 1
            continue

        if state == "block_comment":
            if char == "*" and nxt == "/":
                buffer.append(" ")
                state = "normal"
                offset += 2
                continue
            if char == "\n":
                buffer.append(char)
                line += 1
            offset += 1
            continue

        if state == "normal" and char == "-" and nxt == "-":
            buffer.append(" ")
            state = "line_comment"
            offset += 2
            continue
        if state == "normal" and char == "/" and nxt == "*":
            buffer.append(" ")
            state = "block_comment"
            offset += 2
            continue

        if start_line is None and not char.isspace():
            start_line = line

        if char == "'" and state != "double":
            buffer.append(char)
            if state == "single" and nxt == "'":
                buffer.append(nxt)
                offset += 2
                continue
            state = "normal" if state == "single" else "single"
            offset += 1
            continue

        if char == '"' and state != "single":
            buffer.append(char)
            if state == "double" and nxt == '"':
                buffer.append(nxt)
                offset += 2
                continue
            state = "normal" if state == "double" else "double"
            offset += 1
            continue

        if char == ";" and state == "normal":
            statement_text = "".join(buffer).strip()
            if statement_text:
                statement_index += 1
                yield _Statement(statement_text, start_line or line, line, statement_index)
            buffer.clear()
            start_line = None
            offset += 1
            continue

        buffer.append(char)
        if char == "\n":
            line += 1
        offset += 1

    _check_cancel(cancel)
    _report(progress, total, total)
    if state in {"single", "double", "block_comment"} and warnings is not None:
        labels = {"single": "字符串", "double": "双引号标识符", "block_comment": "块注释"}
        warnings.append(f"第 {start_line or line} 行附近存在未闭合的{labels[state]}；末尾内容仅作文本保留。")
    tail = "".join(buffer).strip()
    if tail:
        statement_index += 1
        yield _Statement(tail, start_line or line, line, statement_index)


def _split_sql_list(text: str) -> tuple[str, ...]:
    parts: list[str] = []
    buffer: list[str] = []
    depth = 0
    state = "normal"
    offset = 0
    while offset < len(text):
        char = text[offset]
        nxt = text[offset + 1] if offset + 1 < len(text) else ""
        if char == "'" and state != "double":
            buffer.append(char)
            if state == "single" and nxt == "'":
                buffer.append(nxt)
                offset += 2
                continue
            state = "normal" if state == "single" else "single"
            offset += 1
            continue
        if char == '"' and state != "single":
            buffer.append(char)
            if state == "double" and nxt == '"':
                buffer.append(nxt)
                offset += 2
                continue
            state = "normal" if state == "double" else "double"
            offset += 1
            continue
        if state == "normal":
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    raise ValueError("括号不平衡")
            elif char == "," and depth == 0:
                part = "".join(buffer).strip()
                if not part:
                    raise ValueError("逗号列表含空项")
                parts.append(part)
                buffer.clear()
                offset += 1
                continue
        buffer.append(char)
        offset += 1
    if state != "normal" or depth != 0:
        raise ValueError("引号或括号不平衡")
    final = "".join(buffer).strip()
    if not final:
        raise ValueError("逗号列表含空项")
    parts.append(final)
    return tuple(parts)


def _identifier(token: str) -> str:
    value = token.strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1].replace('""', '"')
    if not re.fullmatch(r"[A-Za-z_][\w$#]*", value):
        raise ValueError(f"无效标识符：{value[:60]}")
    return value.upper()


def _qualified_parts(text: str) -> tuple[str, ...]:
    tokens = re.findall(_IDENTIFIER, text)
    compact = re.sub(r"\s+", "", text)
    rebuilt = ".".join(token.replace(" ", "") for token in tokens)
    if rebuilt != compact:
        raise ValueError(f"无效对象名：{text[:80]}")
    return tuple(_identifier(token) for token in tokens)


def _table_name(text: str) -> tuple[str, str]:
    parts = _qualified_parts(text)
    if len(parts) == 1:
        return "", parts[0]
    if len(parts) == 2:
        return parts
    raise ValueError(f"无效表名：{text[:80]}")


def _literal(token: str) -> str | None:
    value = token.strip()
    if value.upper() == "NULL":
        return None
    quoted = value[1:] if len(value) > 1 and value[0] in "Nn" and value[1] == "'" else value
    if quoted.startswith("'"):
        if not quoted.endswith("'") or len(quoted) < 2:
            raise ValueError("字符串未闭合")
        inner = quoted[1:-1]
        output: list[str] = []
        offset = 0
        while offset < len(inner):
            if inner[offset] == "'":
                if offset + 1 >= len(inner) or inner[offset + 1] != "'":
                    raise ValueError("字符串内含无效单引号")
                output.append("'")
                offset += 2
            else:
                output.append(inner[offset])
                offset += 1
        return "".join(output)
    # Expressions are shown exactly as source text; they are never evaluated.
    return value


def _parse_insert(statement: _Statement) -> tuple[str, str, _PendingRow]:
    match = _INSERT_RE.match(statement.text)
    if not match:
        raise ValueError("只支持显式列名的 INSERT ... VALUES 单行记录")
    schema, table = _table_name(match.group("target"))
    columns = tuple(_identifier(item) for item in _split_sql_list(match.group("columns")))
    values = tuple(_literal(item) for item in _split_sql_list(match.group("values")))
    if len(columns) != len(values):
        raise ValueError(f"列数 {len(columns)} 与值数 {len(values)} 不一致")
    return schema, table, _PendingRow(
        columns, values, statement.start_line, statement.end_line, statement.index
    )


def _matching_close(text: str, open_index: int) -> int:
    depth = 0
    state = "normal"
    offset = open_index
    while offset < len(text):
        char = text[offset]
        nxt = text[offset + 1] if offset + 1 < len(text) else ""
        if char == "'" and state != "double":
            if state == "single" and nxt == "'":
                offset += 2
                continue
            state = "normal" if state == "single" else "single"
        elif char == '"' and state != "single":
            if state == "double" and nxt == '"':
                offset += 2
                continue
            state = "normal" if state == "double" else "double"
        elif state == "normal":
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return offset
        offset += 1
    raise ValueError("CREATE TABLE 缺少右括号")


def _parse_create(statement: _Statement) -> PreviewTable:
    match = _CREATE_RE.match(statement.text)
    if not match:
        raise ValueError("不是受支持的 CREATE TABLE")
    schema, name = _table_name(match.group("target"))
    open_index = match.end() - 1
    body = statement.text[open_index + 1 : _matching_close(statement.text, open_index)]
    columns: list[str] = []
    types: dict[str, str] = {}
    nullable: dict[str, bool | None] = {}
    for definition in _split_sql_list(body):
        if re.match(
            r"^\s*(?:CONSTRAINT|PRIMARY|CLUSTER|UNIQUE|FOREIGN|CHECK)\b",
            definition,
            re.IGNORECASE,
        ):
            continue
        column_match = re.match(
            rf"^\s*(?P<name>{_IDENTIFIER})\s+(?P<rest>.+)$",
            definition,
            re.IGNORECASE | re.DOTALL,
        )
        if not column_match:
            continue
        column = _identifier(column_match.group("name"))
        rest = column_match.group("rest").strip()
        boundary = re.search(
            r"\s+(?:NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT|ENABLE)\b",
            rest,
            re.IGNORECASE,
        )
        sql_type = (rest[: boundary.start()] if boundary else rest).strip()
        if not sql_type:
            continue
        columns.append(column)
        types[column] = re.sub(r"\s+", " ", sql_type)
        nullable[column] = re.search(r"\bNOT\s+NULL\b", rest, re.IGNORECASE) is None
    if not columns:
        raise ValueError("CREATE TABLE 中未识别到字段定义")
    return PreviewTable(
        schema_name=schema,
        name=name,
        columns=columns,
        column_types=types,
        column_nullable=nullable,
        start_line=statement.start_line,
        end_line=statement.end_line,
        statement_index=statement.index,
    )


def _merge_columns(preferred: list[str], observed: list[str]) -> list[str]:
    columns = list(preferred)
    seen = set(columns)
    for column in observed:
        if column not in seen:
            seen.add(column)
            columns.append(column)
    return columns


def parse_sql_text(
    text: str,
    source_path: str | Path | None = None,
    cancel=None,
    progress: Callable[[int, int], None] | None = None,
) -> SqlPreview:
    """Parse static DDL metadata and explicit-column INSERT rows from SQL text.

    Unsupported statements remain valid source text and are counted. Nothing is
    executed, normalized into business objects, deduplicated, or rewritten.
    """
    path_text = str(source_path) if source_path is not None else None
    preview = SqlPreview(source_path=path_text)
    pending: dict[str, list[_PendingRow]] = {}
    table_row_counts: dict[str, int] = {}
    observed_columns: dict[str, list[str]] = {}
    observed_column_sets: dict[str, set[str]] = {}
    pending_cached = 0
    table_comments: dict[str, str] = {}
    column_comments: dict[tuple[str, str], str] = {}
    malformed_warnings: list[str] = []

    for statement in _scan_statements(
        text, cancel=cancel, progress=progress, warnings=preview.warnings
    ):
        _check_cancel(cancel)
        preview.statement_count = statement.index
        upper = statement.text.lstrip()[:32].upper()
        try:
            if _CREATE_RE.match(statement.text):
                table = _parse_create(statement)
                key = table.key
                existing = preview.tables.get(key)
                if existing is not None:
                    table.rows = existing.rows
                    table.total_rows = existing.total_rows
                preview.tables[key] = table
                continue

            table_comment = _COMMENT_TABLE_RE.match(statement.text)
            if table_comment:
                schema, name = _table_name(table_comment.group("target"))
                key = f"{schema}.{name}" if schema else name
                table_comments[key] = _literal(table_comment.group("value")) or ""
                continue

            column_comment = _COMMENT_COLUMN_RE.match(statement.text)
            if column_comment:
                schema, name, column = _qualified_parts(column_comment.group("target"))
                key = f"{schema}.{name}" if schema else name
                column_comments[(key, column)] = _literal(column_comment.group("value")) or ""
                continue

            if re.match(r"^\s*INSERT\b", statement.text, re.IGNORECASE):
                schema, name, row = _parse_insert(statement)
                key = f"{schema}.{name}" if schema else name
                table_row_counts[key] = table_row_counts.get(key, 0) + 1
                order = observed_columns.setdefault(key, [])
                seen = observed_column_sets.setdefault(key, set())
                for column in row.columns:
                    if column not in seen:
                        seen.add(column)
                        order.append(column)
                if pending_cached < MAX_CACHED_ROWS:
                    pending.setdefault(key, []).append(row)
                    pending_cached += 1
                continue

            if upper.startswith("DELETE"):
                preview.delete_statement_count += 1
            preview.unsupported_count += 1
        except ValueError as error:
            preview.unsupported_count += 1
            if len(malformed_warnings) < 20:
                malformed_warnings.append(
                    f"第 {statement.start_line}–{statement.end_line} 行：{error}"
                )

    preview.warnings.extend(malformed_warnings)
    if preview.delete_statement_count:
        preview.warnings.append(
            f"包含 {preview.delete_statement_count} 条 DELETE；仅作为模型修正 SQL 文本提示，"
            "工作台不会执行、阻止或改写源码。"
        )

    cached = 0
    for key, total_rows in table_row_counts.items():
        rows = pending.get(key, [])
        table = preview.tables.get(key)
        if table is None:
            schema, name = key.split(".", 1) if "." in key else ("", key)
            table = PreviewTable(schema_name=schema, name=name)
            preview.tables[key] = table
        table.columns = _merge_columns(table.columns, observed_columns.get(key, []))
        for column in table.columns:
            table.column_types.setdefault(column, UNKNOWN_TYPE)
            table.column_nullable.setdefault(column, None)
        positions = {column: index for index, column in enumerate(table.columns)}
        table.total_rows = total_rows
        preview.total_rows += total_rows
        for pending_row in rows:
            aligned: list[str | None] = [None] * len(table.columns)
            for column, value in zip(pending_row.columns, pending_row.values, strict=True):
                aligned[positions[column]] = value
            table.rows.append(
                PreviewRow(
                    tuple(aligned),
                    pending_row.start_line,
                    pending_row.end_line,
                    pending_row.statement_index,
                    path_text,
                )
            )
            cached += 1

    for key, table in preview.tables.items():
        table.comment = table_comments.get(key, table.comment)
        for column in table.columns:
            table.column_types.setdefault(column, UNKNOWN_TYPE)
            table.column_nullable.setdefault(column, None)
            if (key, column) in column_comments:
                table.column_comments[column] = column_comments[(key, column)]

    preview.cached_rows = cached
    if preview.cache_truncated:
        preview.warnings.append(
            f"全文件共 {preview.total_rows:,} 条静态 INSERT 记录；当前缓存并显示前 "
            f"{preview.cached_rows:,} 条。语句数和各表记录总数仍按完整文件统计。"
        )
    return preview


class SqlTableModel(QAbstractTableModel):
    """Virtual read-only model over one cached PreviewTable."""

    RawValueRole = int(Qt.ItemDataRole.UserRole) + 1

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table: PreviewTable | None = None

    def set_table(self, table: PreviewTable | None) -> None:
        self.beginResetModel()
        self.table = table
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt API
        return 0 if parent.isValid() or self.table is None else len(self.table.rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt API
        return 0 if parent.isValid() or self.table is None else len(self.table.columns)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or self.table is None:
            return None
        value = self.table.rows[index.row()].values[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return "NULL" if value is None else value
        if role == Qt.ItemDataRole.ToolTipRole:
            return "SQL NULL" if value is None else value
        if role == self.RawValueRole:
            return value
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole or self.table is None:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.table.columns[section]
        return section + 1

    def row_at(self, row: int) -> PreviewRow | None:
        if self.table is None or not 0 <= row < len(self.table.rows):
            return None
        return self.table.rows[row]


class SqlFilterProxyModel(QSortFilterProxyModel):
    """View-only all-column filter; it never mutates or deduplicates source rows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._query = ""
        self.setDynamicSortFilter(True)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def set_query(self, text: str) -> None:
        self._query = text.casefold()
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:  # noqa: N802
        if not self._query:
            return True
        model = self.sourceModel()
        if not isinstance(model, SqlTableModel) or model.table is None:
            return False
        values = model.table.rows[source_row].values
        return any(value is not None and self._query in value.casefold() for value in values)
