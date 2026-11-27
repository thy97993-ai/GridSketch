"""Small, dialect-tolerant SQL statement, DDL and INSERT parser.

The parser reads text only. It never executes SQL and intentionally preserves raw
scalar text so identifiers and leading zeros cannot be lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator

from .errors import SqlParseError
from .models import ObservedColumn, ObservedSchema, ObservedTable


@dataclass(frozen=True)
class SqlStatement:
    text: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class InsertRecord:
    schema_name: str
    table_name: str
    columns: tuple[str, ...]
    values: tuple[str | None, ...]
    raw_values: tuple[str, ...]
    source_line: int

    def as_mapping(self) -> dict[str, str | None]:
        return dict(zip(self.columns, self.values, strict=True))


def iter_sql_statements(path: Path, encoding: str) -> Iterator[SqlStatement]:
    """Yield semicolon-delimited statements while respecting quotes and comments."""
    buffer: list[str] = []
    start_line: int | None = None
    in_single = False
    in_double = False
    in_block_comment = False
    line_number = 0

    with path.open("r", encoding=encoding, errors="strict", newline="") as stream:
        for line_number, line in enumerate(stream, start=1):
            index = 0
            in_line_comment = False
            while index < len(line):
                char = line[index]
                nxt = line[index + 1] if index + 1 < len(line) else ""

                if in_line_comment:
                    if char in "\r\n":
                        if buffer:
                            buffer.append(char)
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
                        if buffer and not buffer[-1].isspace():
                            buffer.append(" ")
                        in_line_comment = True
                        index += 2
                        continue
                    if char == "/" and nxt == "*":
                        if buffer and not buffer[-1].isspace():
                            buffer.append(" ")
                        in_block_comment = True
                        index += 2
                        continue

                if start_line is None and not char.isspace():
                    start_line = line_number

                if char == "'" and not in_double:
                    buffer.append(char)
                    if in_single and nxt == "'":
                        buffer.append(nxt)
                        index += 2
                        continue
                    in_single = not in_single
                    index += 1
                    continue

                if char == '"' and not in_single:
                    buffer.append(char)
                    if in_double and nxt == '"':
                        buffer.append(nxt)
                        index += 2
                        continue
                    in_double = not in_double
                    index += 1
                    continue

                if char == ";" and not in_single and not in_double:
                    text = "".join(buffer).strip()
                    if text:
                        yield SqlStatement(text, start_line or line_number, line_number)
                    buffer.clear()
                    start_line = None
                    index += 1
                    continue

                buffer.append(char)
                index += 1

    if in_single or in_double or in_block_comment:
        state = "quoted string" if in_single else "quoted identifier" if in_double else "block comment"
        raise SqlParseError(
            f"unterminated {state} starting near line {start_line or line_number}"
        )

    tail = "".join(buffer).strip()
    if tail:
        yield SqlStatement(tail, start_line or max(line_number, 1), max(line_number, 1))


def split_sql_list(text: str) -> tuple[str, ...]:
    """Split a SQL comma list without splitting quoted strings or type arguments."""
    parts: list[str] = []
    buffer: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    index = 0
    while index < len(text):
        char = text[index]
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if char == "'" and not in_double:
            buffer.append(char)
            if in_single and nxt == "'":
                buffer.append(nxt)
                index += 2
                continue
            in_single = not in_single
            index += 1
            continue
        if char == '"' and not in_single:
            buffer.append(char)
            if in_double and nxt == '"':
                buffer.append(nxt)
                index += 2
                continue
            in_double = not in_double
            index += 1
            continue
        if not in_single and not in_double:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    raise SqlParseError("unbalanced closing parenthesis")
            elif char == "," and depth == 0:
                parts.append("".join(buffer).strip())
                buffer.clear()
                index += 1
                continue
        buffer.append(char)
        index += 1
    if in_single or in_double or depth != 0:
        raise SqlParseError("unbalanced quote or parenthesis in SQL list")
    parts.append("".join(buffer).strip())
    return tuple(parts)


def _unquote_identifier(text: str) -> str:
    value = text.strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1].replace('""', '"')
    if not value:
        raise SqlParseError("empty SQL identifier")
    return value.upper()


def _parse_qualified_name(text: str) -> tuple[str, str]:
    pieces = split_sql_list(text.replace(".", ",", 1)) if "." in text else (text,)
    if len(pieces) == 1:
        return "", _unquote_identifier(pieces[0])
    if len(pieces) == 2:
        return _unquote_identifier(pieces[0]), _unquote_identifier(pieces[1])
    raise SqlParseError(f"invalid qualified name: {text}")


def parse_sql_literal(token: str) -> str | None:
    value = token.strip()
    if value.upper() == "NULL":
        return None
    prefix = ""
    quoted = value
    if len(value) >= 2 and value[0].upper() == "N" and value[1] == "'":
        prefix, quoted = value[0], value[1:]
    if quoted.startswith("'"):
        if len(quoted) < 2 or not quoted.endswith("'"):
            raise SqlParseError(f"unterminated SQL literal: {value[:80]}")
        inner = quoted[1:-1]
        index = 0
        output: list[str] = []
        while index < len(inner):
            if inner[index] == "'":
                if index + 1 < len(inner) and inner[index + 1] == "'":
                    output.append("'")
                    index += 2
                    continue
                raise SqlParseError(f"invalid quote in SQL literal: {value[:80]}")
            output.append(inner[index])
            index += 1
        return "".join(output)
    if "'" in value or prefix:
        raise SqlParseError(f"malformed SQL literal: {value[:80]}")
    return value


_INSERT_RE = re.compile(
    r"^\s*INSERT\s+INTO\s+"
    r"(?P<target>(?:\"[^\"]+\"|[A-Za-z_][\w$]*)(?:\s*\.\s*(?:\"[^\"]+\"|[A-Za-z_][\w$]*))?)"
    r"\s*\((?P<columns>.*?)\)\s*VALUES\s*\((?P<values>.*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_INSERT_TARGET_RE = re.compile(
    r"^\s*INSERT\s+INTO\s+"
    r"(?P<target>(?:\"[^\"]+\"|[A-Za-z_][\w$]*)(?:\s*\.\s*(?:\"[^\"]+\"|[A-Za-z_][\w$]*))?)",
    re.IGNORECASE | re.DOTALL,
)


def parse_insert_target(statement: SqlStatement) -> tuple[str, str] | None:
    """Best-effort target extraction for attributing malformed INSERT rows."""
    match = _INSERT_TARGET_RE.match(statement.text)
    if not match:
        return None
    target = re.sub(r"\s+", "", match.group("target"))
    return _parse_qualified_name(target)


def parse_insert(statement: SqlStatement) -> InsertRecord:
    match = _INSERT_RE.match(statement.text)
    if not match:
        raise SqlParseError("unsupported or malformed INSERT statement")
    target = re.sub(r"\s+", "", match.group("target"))
    schema_name, table_name = _parse_qualified_name(target)
    columns = tuple(_unquote_identifier(item) for item in split_sql_list(match.group("columns")))
    if len(columns) != len(set(columns)):
        raise SqlParseError("INSERT contains duplicate column names")
    raw_values = split_sql_list(match.group("values"))
    if len(columns) != len(raw_values):
        raise SqlParseError(
            f"INSERT has {len(columns)} columns but {len(raw_values)} values"
        )
    values = tuple(parse_sql_literal(item) for item in raw_values)
    return InsertRecord(
        schema_name=schema_name,
        table_name=table_name,
        columns=columns,
        values=values,
        raw_values=raw_values,
        source_line=statement.start_line,
    )


_CREATE_TABLE_RE = re.compile(
    r"^\s*CREATE\s+TABLE\s+"
    r"(?P<target>(?:\"[^\"]+\"|[A-Za-z_][\w$]*)(?:\s*\.\s*(?:\"[^\"]+\"|[A-Za-z_][\w$]*))?)"
    r"\s*\(",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_TABLE_RE = re.compile(
    r"^\s*COMMENT\s+ON\s+TABLE\s+(?P<target>.+?)\s+IS\s+(?P<value>N?'.*')\s*$",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_COLUMN_RE = re.compile(
    r"^\s*COMMENT\s+ON\s+COLUMN\s+(?P<target>.+?)\s+IS\s+(?P<value>N?'.*')\s*$",
    re.IGNORECASE | re.DOTALL,
)


def canonical_sql_type(text: str) -> str:
    value = re.sub(r"\s+", " ", text.strip().upper())
    value = re.sub(r"\s*,\s*", ",", value)
    value = re.sub(r"\(\s*", "(", value)
    value = re.sub(r"\s*\)", ")", value)
    return value


def parse_create_table(statement: SqlStatement, source_file: str | None = None) -> ObservedTable:
    match = _CREATE_TABLE_RE.match(statement.text)
    if not match:
        raise SqlParseError("not a CREATE TABLE statement")
    target = re.sub(r"\s+", "", match.group("target"))
    schema_name, table_name = _parse_qualified_name(target)
    open_index = match.end() - 1
    close_index = statement.text.rfind(")")
    if close_index <= open_index:
        raise SqlParseError("CREATE TABLE has no closing parenthesis")
    body = statement.text[open_index + 1 : close_index]
    columns: list[ObservedColumn] = []
    for definition in split_sql_list(body):
        if re.match(
            r"^\s*(?:CONSTRAINT|PRIMARY|CLUSTER|UNIQUE|FOREIGN|CHECK)\b",
            definition,
            re.IGNORECASE,
        ):
            continue
        column_match = re.match(
            r'^\s*(?P<name>"(?:[^"]|"")+"|[A-Za-z_][\w$]*)\s+(?P<rest>.+)$',
            definition,
            re.DOTALL,
        )
        if not column_match:
            continue
        name = _unquote_identifier(column_match.group("name"))
        rest = column_match.group("rest").strip()
        type_match = re.match(
            r"(?P<type>[A-Za-z_][\w$]*(?:\s*\([^)]*\))?)",
            rest,
            re.IGNORECASE,
        )
        if not type_match:
            continue
        sql_type = canonical_sql_type(type_match.group("type"))
        nullable = re.search(r"\bNOT\s+NULL\b", rest, re.IGNORECASE) is None
        columns.append(
            ObservedColumn(
                name=name,
                ordinal=len(columns),
                sql_type=sql_type,
                nullable=nullable,
            )
        )
    if not columns:
        raise SqlParseError(f"CREATE TABLE {table_name} contains no recognized columns")
    column_names = [column.name for column in columns]
    if len(column_names) != len(set(column_names)):
        raise SqlParseError(f"CREATE TABLE {table_name} contains duplicate column names")
    primary_match = re.search(
        r"(?:CLUSTER\s+)?PRIMARY\s+KEY\s*\((?P<columns>[^)]*)\)",
        body,
        re.IGNORECASE | re.DOTALL,
    )
    declared_primary_key: tuple[str, ...] = ()
    if primary_match:
        declared_primary_key = tuple(
            _unquote_identifier(item)
            for item in split_sql_list(primary_match.group("columns"))
        )
    return ObservedTable(
        schema_name=schema_name,
        name=table_name,
        columns=tuple(columns),
        declared_primary_key=declared_primary_key,
        source_file=source_file,
        source_line=statement.start_line,
    )


def _parse_column_comment_target(text: str) -> tuple[str, str, str]:
    compact = re.sub(r"\s+", "", text)
    matches = re.findall(r'"([^"]+)"|([A-Za-z_][\w$]*)', compact)
    names = [quoted or bare for quoted, bare in matches]
    if len(names) != 3:
        raise SqlParseError(f"invalid COMMENT ON COLUMN target: {text}")
    return tuple(name.upper() for name in names)  # type: ignore[return-value]


def parse_observed_schema(
    statements: Iterable[SqlStatement], *, source_file: str | None = None
) -> ObservedSchema:
    tables: dict[str, ObservedTable] = {}
    table_comments: dict[str, str] = {}
    column_comments: dict[tuple[str, str], str] = {}
    schema_name = ""
    for statement in statements:
        if _CREATE_TABLE_RE.match(statement.text):
            table = parse_create_table(statement, source_file)
            schema_name = schema_name or table.schema_name
            tables[table.name] = table
            continue
        table_comment = _COMMENT_TABLE_RE.match(statement.text)
        if table_comment:
            _, table_name = _parse_qualified_name(
                re.sub(r"\s+", "", table_comment.group("target"))
            )
            table_comments[table_name] = parse_sql_literal(table_comment.group("value")) or ""
            continue
        column_comment = _COMMENT_COLUMN_RE.match(statement.text)
        if column_comment:
            _, table_name, column_name = _parse_column_comment_target(
                column_comment.group("target")
            )
            column_comments[(table_name, column_name)] = (
                parse_sql_literal(column_comment.group("value")) or ""
            )

    enriched: list[ObservedTable] = []
    for table in tables.values():
        columns = tuple(
            replace(
                column,
                comment=column_comments.get((table.name, column.name)),
            )
            for column in table.columns
        )
        enriched.append(
            replace(
                table,
                columns=columns,
                comment=table_comments.get(table.name),
            )
        )
    return ObservedSchema(
        schema_name=schema_name,
        tables=tuple(sorted(enriched, key=lambda table: table.name)),
    )


def is_insert(statement: SqlStatement) -> bool:
    return re.match(r"^\s*INSERT\b", statement.text, re.IGNORECASE) is not None


def is_create_table(statement: SqlStatement) -> bool:
    return _CREATE_TABLE_RE.match(statement.text) is not None
