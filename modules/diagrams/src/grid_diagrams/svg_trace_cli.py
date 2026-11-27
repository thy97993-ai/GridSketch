"""CLI for model-based supply_trace and explicit semantic SVG inputs."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
import re
import sys
from pathlib import Path
from typing import Sequence

from .outputs import stable_json_dumps
from .svg_trace import generate_supply_trace_from_svg
from .trace import DEFAULT_TRACE_PATHS


_INVALID_WINDOWS_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _next_run_output_directory(
    output_root: Path,
    *,
    target_selector: str | None,
    timestamp: str | None = None,
) -> Path:
    """Return a new target-and-time run directory below ``output_root``.

    The CLI treats ``--output`` as a results root, matching the single_line
    single-line entry point.  Keeping allocation here (rather than in the
    library API) preserves the library's existing explicit-directory contract
    for callers that need deterministic paths in tests or integrations.
    """

    raw_label = str(target_selector or "supply_trace").strip()
    safe_label = _INVALID_WINDOWS_PATH_CHARS.sub("_", raw_label)
    safe_label = re.sub(r"_+", "_", safe_label).strip(" ._")
    if not safe_label:
        safe_label = "supply_trace"
    safe_label = safe_label[:80].rstrip(" ._") or "supply_trace"
    run_timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{safe_label}_{run_timestamp}"
    candidate = output_root / stem
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def _print_progress(message: str) -> None:
    """Keep progress on stderr so stdout remains a machine-readable JSON result."""

    print(f"[GRIDSKETCH supply_trace] {message}", file=sys.stderr, flush=True)


def _open_output(path: Path) -> None:
    """Open a completed SVG with the host OS's associated application."""

    if sys.platform != "win32":
        _print_progress(
            f"未自动打开 SVG（当前平台不是 Windows）：{path}"
        )
        return
    try:
        os.startfile(str(path))  # type: ignore[attr-defined,no-untyped-call]
    except OSError as exc:
        _print_progress(f"自动打开 SVG 失败：{exc}；文件仍在 {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gridsketch-supply-trace-svg",
        description=(
            "Generate a supply_trace supply trace directly from a model snapshot, "
            "or use an explicitly supplied semantic SVG."
        ),
    )
    parser.add_argument(
        "--svg-input",
        type=Path,
        help=(
            "optional single_line semantic single_line.svg; omit for direct model tracing"
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        help=(
            "target equipment raw ID, exact name, or unique name prefix; "
            "the target must be an equipment node"
        ),
    )
    parser.add_argument(
        "--target-feeder",
        help=(
            "目标设备名称重名时指定所属馈线的 ID 或名称；不提供时在交互终端中询问"
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help=(
            "output root outside every input root; each normal run creates a "
            "new target-and-time subdirectory"
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help=(
            "optional full derived-SQL snapshot directory; use this when the "
            "single_line SVG contract is display-scoped and backup feeders must be searched; "
            "defaults to examples/demo/project.json when both input paths are omitted"
        ),
    )
    parser.add_argument("--trace-mode", choices=("definite", "possible"), default="definite")
    parser.add_argument("--max-paths", type=int, default=DEFAULT_TRACE_PATHS)
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "legacy direct-output mode: write into --output itself and explicitly "
            "replace supply_trace.svg/json and generation_summary.json"
        ),
    )
    parser.add_argument(
        "--open-output",
        action="store_true",
        help="完成后用系统默认程序打开生成的 supply_trace.svg",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output_dir = (
            args.output
            if args.force
            else _next_run_output_directory(
                args.output,
                target_selector=args.target,
            )
        )
        _print_progress(f"本次输出目录：{output_dir}")
        result = generate_supply_trace_from_svg(
            svg_input=args.svg_input,
            target_selector=args.target,
            output_dir=output_dir,
            trace_mode=args.trace_mode,
            max_paths=args.max_paths,
            dataset_dir=args.dataset_dir,
            target_feeder_selector=args.target_feeder,
            interactive_target_selection=True,
            force=args.force,
            progress_callback=_print_progress,
        )
    except (FileExistsError, FileNotFoundError, LookupError, ValueError) as exc:
        print(f"gridsketch-supply-trace-svg: error: {exc}", file=sys.stderr)
        return 2
    print(
        "[GRIDSKETCH supply_trace] 生成完成。追溯图、路径数据和摘要已保存。",
        file=sys.stderr,
        flush=True,
    )
    if args.open_output:
        _open_output(result.output_svg)
    print(
        stable_json_dumps(
            {
                "source_svg": result.source_svg,
                "target_raw_id": result.target_raw_id,
                "path_count": result.path_count,
                "backup_path_count": result.backup_path_count,
                "outputs": {
                    "svg": result.output_svg,
                    "json": result.output_json,
                    "summary": result.summary_path,
                },
            }
        ),
        end="",
    )
    return 0


__all__ = ["build_parser", "main"]
