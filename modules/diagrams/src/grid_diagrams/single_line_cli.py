"""CLI for the general single-feeder SQL-to-single-line pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime
import re
import sys
from pathlib import Path
from typing import Sequence

from .outputs import stable_json_dumps
from .single_line import generate_single_line_diagram


_INVALID_WINDOWS_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _next_run_output_directory(
    output_root: Path,
    *,
    feeder_selector: str | None,
    timestamp: str | None = None,
) -> Path:
    """Return a new deterministic run directory below ``output_root``."""

    raw_label = str(feeder_selector or "single_feeder").strip()
    safe_label = _INVALID_WINDOWS_PATH_CHARS.sub("_", raw_label)
    safe_label = re.sub(r"_+", "_", safe_label).strip(" ._")
    if not safe_label:
        safe_label = "single_feeder"
    safe_label = safe_label[:80].rstrip(" ._") or "single_feeder"
    run_timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{safe_label}_{run_timestamp}"
    candidate = output_root / stem
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gridsketch-single-line",
        description=(
            "Generate one auditable single-line SVG from a ProjectContext-compatible "
            "SQL package. The feeder is auto-selected when the package contains exactly one."
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help=(
            "read-only SQL package directory containing date.sql plus the required "
            "equipment, terminal, room, feeder, and state INSERT files; when all "
            "input options are omitted, uses examples/demo/project.json"
        ),
    )
    parser.add_argument(
        "--sql-input",
        type=Path,
        help=(
            "complete SQL package directory or one self-contained .sql script "
            "containing both CREATE TABLE and all required INSERT statements"
        ),
    )
    parser.add_argument(
        "--context-artifact",
        type=Path,
        help="trusted grid_model ProjectContext artifact directory",
    )
    parser.add_argument(
        "--audit-reference-svg",
        type=Path,
        help=(
            "exact model target SVG used only after rendering for audit; "
            "it never supplies coordinates, room membership, edges, or layout"
        ),
    )
    parser.add_argument(
        "--feeder",
        help=(
            "feeder raw ID, exact name, or unique name prefix; optional only for a "
            "single-feeder SQL package"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help=(
            "output root outside every input root; each normal run creates a "
            "new feeder-and-time subdirectory"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "legacy direct-output mode: write into --output itself and explicitly "
            "replace single_line.svg/json and generation_summary.json"
        ),
    )
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help=(
            "opt in to stopping when the engineering geometry/semantic audit "
            "reports a failure; the default records the audit and writes output"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sql_input is not None and (
        args.context_artifact is not None or args.dataset_dir is not None
    ):
        parser.error(
            "--sql-input is mutually exclusive with --context-artifact and --dataset-dir"
        )
    sql_file = None
    dataset_dir = args.dataset_dir
    if args.sql_input is not None:
        if args.sql_input.is_dir():
            dataset_dir = args.sql_input
        elif args.sql_input.is_file() and args.sql_input.suffix.casefold() == ".sql":
            sql_file = args.sql_input
        else:
            parser.error(
                "--sql-input must be a complete SQL package directory or a "
                "self-contained .sql file"
            )
    try:
        output_dir = (
            args.output
            if args.force
            else _next_run_output_directory(
                args.output,
                feeder_selector=args.feeder,
            )
        )
        result = generate_single_line_diagram(
            context_artifact=args.context_artifact,
            dataset_dir=dataset_dir,
            sql_file=sql_file,
            audit_reference_svg=args.audit_reference_svg,
            output_dir=output_dir,
            feeder_selector=args.feeder,
            force=args.force,
            strict_quality=args.strict_quality,
        )
    except (
        FileExistsError,
        FileNotFoundError,
        LookupError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"gridsketch-single-line: error: {exc}", file=sys.stderr)
        return 2

    print(stable_json_dumps(result), end="")
    return 0


__all__ = ["build_parser", "main"]
