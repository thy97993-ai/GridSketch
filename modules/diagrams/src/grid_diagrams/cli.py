"""CLI for the four complete task views."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .models import TraceMode
from .outputs import stable_json_dumps
from .pipeline import generate_all_diagrams
from .trace import DEFAULT_TRACE_PATHS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gridsketch-diagrams",
        description=(
            "Generate complete single_line, tie_relation, station_total, and "
            "supply_trace pairs."
        ),
    )
    parser.add_argument(
        "--context-artifact",
        type=Path,
        help="trusted grid_model ProjectContext artifact directory",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help=(
            "SQL dataset directory; builds a context when no artifact is given, "
            "or verifies the artifact against this dataset; when omitted with no "
            "artifact, uses examples/demo/project.json"
        ),
    )
    parser.add_argument(
        "--feeder-tie-catalog",
        type=Path,
        help=(
            "required model_input catalogs/feeder-tie-catalog.json providing "
            "full-state tie relations; defaults to examples/demo/project.json"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="destination directory, outside every input root",
    )
    parser.add_argument(
        "--feeder",
        required=True,
        help="feeder raw ID, exact name, or unique name prefix",
    )
    parser.add_argument(
        "--station",
        default="SUB004",
        help=(
            "focus-station raw ID/name selector for its all-line tie total "
            "(default model test case: SUB004)"
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        help="equipment raw ID, exact name, or unique name prefix for source trace",
    )
    parser.add_argument(
        "--trace-mode",
        choices=tuple(mode.value for mode in TraceMode),
        default=TraceMode.DEFINITE.value,
        help="definite blocks unknown switches; possible may traverse them",
    )
    parser.add_argument(
        "--max-paths",
        type=int,
        default=DEFAULT_TRACE_PATHS,
        help=f"maximum returned source paths (default: {DEFAULT_TRACE_PATHS})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly replace the four complete output pairs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = generate_all_diagrams(
            context_artifact=args.context_artifact,
            dataset_dir=args.dataset_dir,
            feeder_tie_catalog=args.feeder_tie_catalog,
            output_dir=args.output,
            feeder_selector=args.feeder,
            station_selector=args.station,
            target_selector=args.target,
            trace_mode=args.trace_mode,
            max_paths=args.max_paths,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, LookupError, ValueError) as exc:
        print(f"gridsketch-diagrams: error: {exc}", file=sys.stderr)
        return 2

    print(
        stable_json_dumps(
            {
                "dataset_fingerprint": result.dataset_fingerprint,
                "feeder_id": result.feeder_id,
                "station_id": result.station_id,
                "target_node_key": result.target_node_key,
                "confirmed_tie_switch_count": result.confirmed_tie_switch_count,
                "confirmed_tie_pair_count": result.confirmed_tie_pair_count,
                "artifacts": result.artifacts,
            }
        ),
        end="",
    )
    return 0


__all__ = ["build_parser", "main"]
