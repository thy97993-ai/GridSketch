"""Command-line entry point for the SQL inspection layer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .canonical import load_canonical_tables
from .context import load_project_context
from .inspector import inspect_sql_dataset, write_inspection_result
from .persistence import save_project_context


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridsketch-sql")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect", help="只读盘点并校验 SQL 数据集")
    inspect_parser.add_argument("dataset_dir", type=Path)
    inspect_parser.add_argument("--output", type=Path, required=True)
    inspect_parser.add_argument("--contract", type=Path)
    inspect_parser.add_argument("--strict", action="store_true")
    inspect_parser.add_argument("--max-issue-samples", type=int, default=1000)
    validate_parser = subparsers.add_parser(
        "validate-tables",
        help="执行盘点、RawTables加载和CanonicalTables规范化全链路验证",
    )
    validate_parser.add_argument("dataset_dir", type=Path)
    validate_parser.add_argument("--output", type=Path, required=True)
    validate_parser.add_argument("--contract", type=Path)
    validate_parser.add_argument("--strict", action="store_true")
    validate_parser.add_argument("--max-issue-samples", type=int, default=1000)
    model_parser = subparsers.add_parser(
        "validate-model",
        help="执行到GridCatalog和RelationIndex的完整模型构建验证",
    )
    model_parser.add_argument("dataset_dir", type=Path)
    model_parser.add_argument("--output", type=Path, required=True)
    model_parser.add_argument("--contract", type=Path)
    model_parser.add_argument("--strict", action="store_true")
    model_parser.add_argument("--max-issue-samples", type=int, default=1000)
    context_parser = subparsers.add_parser(
        "build-context",
        help="从SQL构建并保存可快速打开的ProjectContext快照",
    )
    context_parser.add_argument("dataset_dir", type=Path)
    context_parser.add_argument("--output", type=Path, required=True)
    context_parser.add_argument("--contract", type=Path)
    context_parser.add_argument("--max-issue-samples", type=int, default=1000)
    return parser


def _write_table_reports(result: object, output: Path, dataset: Path) -> tuple[Path, ...]:
    canonical = result
    output = output.resolve()
    dataset = dataset.resolve()
    try:
        output.relative_to(dataset)
    except ValueError:
        pass
    else:
        raise ValueError("table validation output directory must not be inside dataset")
    output.mkdir(parents=True, exist_ok=True)
    raw_result = canonical.raw_load_result
    if raw_result is None:
        raise ValueError("canonical result does not contain a raw load result")
    table_counts = [
        {
            "table_name": table.name,
            "raw_row_count": table.row_count,
            "canonical_row_count": canonical.tables.get(table.name).row_count,
            "duplicate_row_count": table.duplicate_row_count,
        }
        for table in raw_result.tables.tables
    ]
    payloads = (
        (output / "raw_load_report.json", raw_result.report.to_dict()),
        (output / "canonicalization_report.json", canonical.report.to_dict()),
        (output / "table_counts.json", table_counts),
    )
    for path, payload in payloads:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    return tuple(path for path, _ in payloads)


def _write_model_reports(
    catalog_result: object,
    relation_result: object,
    output: Path,
    dataset: Path,
) -> tuple[Path, ...]:
    catalog = catalog_result
    relations = relation_result
    output = output.resolve()
    dataset = dataset.resolve()
    try:
        output.relative_to(dataset)
    except ValueError:
        pass
    else:
        raise ValueError("model validation output directory must not be inside dataset")
    output.mkdir(parents=True, exist_ok=True)
    counts = [
        {
            "entity_kind": directory.kind.value,
            "logical_entity_count": directory.key_count,
            "variant_count": directory.variant_count,
        }
        for directory in catalog.catalog.directories
    ]
    payloads = (
        (output / "catalog_build_report.json", catalog.report.to_dict()),
        (output / "relation_build_report.json", relations.report.to_dict()),
        (output / "catalog_counts.json", counts),
    )
    for path, payload in payloads:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    return tuple(path for path, _ in payloads)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        result = inspect_sql_dataset(
            args.dataset_dir,
            contract_path=args.contract,
            strict=False,
            max_issue_samples=args.max_issue_samples,
        )
        paths = write_inspection_result(
            result,
            args.output,
            dataset_dir=args.dataset_dir,
        )
        print(f"dataset fingerprint: {result.manifest.dataset_fingerprint}")
        print(f"SQL files: {result.manifest.file_count}")
        print(f"tables: {result.manifest.table_count}")
        print(f"INSERT records: {result.manifest.total_insert_count}")
        print(
            f"parsed rows: {result.manifest.parsed_row_count}, "
            f"failed INSERTs: {result.manifest.failed_insert_count}"
        )
        print(
            "issues: "
            f"critical={result.report.critical_count}, "
            f"high={result.report.high_count}, "
            f"medium={result.report.medium_count}, "
            f"low={result.report.low_count}"
        )
        for path in paths:
            print(f"wrote: {path}")
        return 2 if args.strict and not result.ok else 0
    if args.command == "validate-tables":
        result = load_canonical_tables(
            args.dataset_dir,
            contract_path=args.contract,
            strict=False,
            max_issue_samples=args.max_issue_samples,
        )
        paths = _write_table_reports(result, args.output, args.dataset_dir)
        raw = result.raw_load_result
        assert raw is not None
        print(f"raw tables: {len(raw.tables.tables)}")
        print(f"raw rows: {raw.tables.total_row_count}")
        print(f"rejected records: {len(raw.rejected_records)}")
        print(f"canonical rows: {result.tables.total_row_count}")
        print(f"failed conversions: {result.report.failed_conversion_count}")
        print(f"source hash gate: disabled (legacy field={raw.report.source_hashes_verified})")
        for path in paths:
            print(f"wrote: {path}")
        valid = raw.report.can_proceed and result.report.can_proceed
        return 2 if args.strict and not valid else 0
    if args.command == "validate-model":
        context = load_project_context(
            args.dataset_dir,
            contract_path=args.contract,
            strict=False,
            max_issue_samples=args.max_issue_samples,
        )
        catalog = context.catalog_result
        relations = context.relation_result
        paths = _write_model_reports(catalog, relations, args.output, args.dataset_dir)
        print(f"catalog entities: {catalog.catalog.total_entity_count}")
        print(f"catalog variants: {catalog.catalog.total_variant_count}")
        print(f"entity relation edges: {relations.report.entity_edge_count}")
        print(f"record relation edges: {relations.report.record_edge_count}")
        print(f"unresolved relations: {relations.report.unresolved_occurrence_count}")
        print(
            "orphan references reconciled: "
            f"{relations.report.orphan_references_reconciled}"
        )
        for path in paths:
            print(f"wrote: {path}")
        return 2 if args.strict and not context.can_proceed else 0
    if args.command == "build-context":
        context = load_project_context(
            args.dataset_dir,
            contract_path=args.contract,
            strict=True,
            max_issue_samples=args.max_issue_samples,
        )
        metadata = save_project_context(context, args.output)
        print(f"dataset fingerprint: {metadata.dataset_fingerprint}")
        print(f"context rows: {metadata.row_count}")
        print(f"catalog entities: {metadata.entity_count}")
        print(f"entity relation edges: {metadata.entity_edge_count}")
        print(f"record relation edges: {metadata.record_edge_count}")
        print(f"payload bytes: {metadata.payload_size_bytes}")
        print(f"payload descriptor: legacy field (unused)")
        print(f"wrote: {args.output.resolve()}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
