"""Versioned semantic contract loading and DDL comparison helpers."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from typing import Any

from .models import (
    ColumnContract,
    DynamicColumnRule,
    KeyContract,
    ReferenceRule,
    ReferenceTarget,
    SchemaRegistry,
    TableContract,
)


def _reference_rule(data: dict[str, Any]) -> ReferenceRule:
    return ReferenceRule(
        targets=tuple(
            ReferenceTarget(
                table=target["table"].upper(),
                column=target["column"].upper(),
            )
            for target in data.get("targets", [])
        ),
        strength=data.get("strength", "soft"),
        source=data.get("source", "semantic_contract"),
        description=data.get("description"),
    )


def _column(data: dict[str, Any]) -> ColumnContract:
    return ColumnContract(
        name=data["name"].upper(),
        ordinal=int(data["ordinal"]),
        sql_type=data["sql_type"].upper(),
        nullable=bool(data["nullable"]),
        logical_type=data["logical_type"],
        role=data["role"],
        required=bool(data.get("required", True)),
        description=data.get("description"),
        references=tuple(_reference_rule(item) for item in data.get("references", [])),
    )


def _table(data: dict[str, Any]) -> TableContract:
    return TableContract(
        schema_name=data.get("schema_name", "EQUIP").upper(),
        name=data["name"].upper(),
        description=data.get("description"),
        columns=tuple(_column(item) for item in data.get("columns", [])),
        keys=tuple(
            KeyContract(
                name=item["name"],
                columns=tuple(column.upper() for column in item["columns"]),
                kind=item["kind"],
                source=item["source"],
                validate_uniqueness=bool(item.get("validate_uniqueness", True)),
            )
            for item in data.get("keys", [])
        ),
        dynamic_columns=tuple(
            DynamicColumnRule(
                pattern=item["pattern"],
                logical_type=item["logical_type"],
                role=item["role"],
                min_count=int(item.get("min_count", 0)),
                replaces=tuple(value.upper() for value in item.get("replaces", [])),
            )
            for item in data.get("dynamic_columns", [])
        ),
    )


def load_schema_registry(path: str | Path | None = None) -> SchemaRegistry:
    """Load the bundled versioned contract or an explicitly supplied JSON contract."""
    if path is None:
        resource = resource_path("public/src/grid_model/resources/schema_registry.v1.json")
        text = resource.read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    registry = SchemaRegistry(
        contract_version=data["contract_version"],
        schema_name=data.get("schema_name", "EQUIP").upper(),
        tables=tuple(_table(item) for item in data["tables"]),
    )
    names = [table.name for table in registry.tables]
    if len(names) != len(set(names)):
        raise ValueError("schema registry contains duplicate table names")
    for table in registry.tables:
        if table.schema_name != registry.schema_name:
            raise ValueError(
                f"{table.name} schema {table.schema_name} differs from registry schema {registry.schema_name}"
            )
        ordinals = [column.ordinal for column in table.columns]
        if ordinals != list(range(len(table.columns))):
            raise ValueError(f"{table.name} column ordinals must be contiguous from zero")
        column_names = [column.name for column in table.columns]
        if len(column_names) != len(set(column_names)):
            raise ValueError(f"{table.name} contains duplicate column names")
        key_names = [key.name for key in table.keys]
        if len(key_names) != len(set(key_names)):
            raise ValueError(f"{table.name} contains duplicate key names")
        for key in table.keys:
            missing = sorted(set(key.columns) - set(column_names))
            if missing:
                raise ValueError(f"{table.name}.{key.name} references missing columns: {missing}")
        for rule in table.dynamic_columns:
            try:
                re.compile(rule.pattern)
            except re.error as error:
                raise ValueError(f"{table.name} has invalid dynamic column pattern: {error}") from error
            missing_replacements = sorted(set(rule.replaces) - set(column_names))
            if missing_replacements:
                raise ValueError(
                    f"{table.name} dynamic rule replaces missing columns: {missing_replacements}"
                )
            if rule.min_count < 0:
                raise ValueError(f"{table.name} dynamic rule min_count cannot be negative")
    table_map = {table.name: table for table in registry.tables}
    for table in registry.tables:
        for column in table.columns:
            for rule in column.references:
                if not rule.targets:
                    raise ValueError(f"{table.name}.{column.name} has an empty reference rule")
                for target in rule.targets:
                    target_table = table_map.get(target.table)
                    if target_table is None:
                        raise ValueError(
                            f"{table.name}.{column.name} references missing table {target.table}"
                        )
                    if target_table.column(target.column) is None:
                        raise ValueError(
                            f"{table.name}.{column.name} references missing column "
                            f"{target.table}.{target.column}"
                        )
    return registry


def dynamic_rule_for_column(table: TableContract, column_name: str) -> DynamicColumnRule | None:
    return next(
        (
            rule
            for rule in table.dynamic_columns
            if re.fullmatch(rule.pattern, column_name, flags=re.IGNORECASE)
        ),
        None,
    )
