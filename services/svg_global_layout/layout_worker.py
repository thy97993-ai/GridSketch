"""Run macro layout and station restoration in one disposable process."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services import __doc__ as _services_bootstrap
from grid_runtime.paths import application_root

REPO = application_root()
sys.path.insert(0, str(REPO / "modules" / "layout"))

from services.svg_global_layout.contracts import (  # noqa: E402
    OPERATION_ID,
    SCHEMA_VERSION,
    read_source,
)


def emit(kind: str, **fields) -> None:
    print(json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)


class ProgressEmitter:
    def __init__(self) -> None:
        self.last = -1

    def send(self, message: str, percent: int, stage: str) -> None:
        value = max(self.last, min(100, max(0, int(percent))))
        self.last = value
        emit("progress", message=message, stage=stage, percent=value)

    def macro(self, stage: str, percent: int) -> None:
        self.send(stage, round(percent * 0.5), "macro_layout")

    def restore(self, stage: str, percent: int) -> None:
        self.send(stage, 50 + round(percent * 0.35), "restore_station_positions")

    def orientation(self, stage: str, percent: int) -> None:
        self.send(stage, 85 + round(percent * 0.14), "device_orientation")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        request = json.load(sys.stdin)
        source = read_source(request)
        output = Path(args.output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)

        from global_graphics import build_macro_layout_session
        from svg_core import SvgDocument

        progress = ProgressEmitter()
        progress.send("正在解析绘图工具单线图", 0, "prepare")
        document = SvgDocument.from_bytes(output / request["source_name"], source)
        if document.format_kind != "single_line":
            raise ValueError("全局布局优化仅支持绘图工具初步生成后的单线图")

        macro_input = document.create_macro_layout_input()
        session = build_macro_layout_session(
            macro_input,
            cancel_check=lambda: False,
            progress=progress.macro,
        )
        document.attach_macro_layout_session(session)
        progress.send("宏节点布局布线完成，正在恢复站房位置", 50, "macro_complete")
        restoration = document.restore_station_shapes(
            cancel_check=lambda: False,
            progress=progress.restore,
        )
        from global_graphics.orientation import optimize_device_orientations
        document, session, restoration, orientation_info = optimize_device_orientations(
            source, output / request["source_name"], document, session, restoration, macro_input.config,
            cancel_check=lambda: False, progress=progress.orientation,
        )
        validation = document.validate()
        if not validation.ok:
            raise ValueError(validation.summary)

        artifact = output / "global-layout-result.svg"
        artifact.write_bytes(document.to_bytes())
        macro = session.metrics
        restored = restoration.metrics
        metrics = {
            "station_count": macro.station_count,
            "atomic_node_count": macro.atomic_node_count,
            "component_count": macro.component_count,
            "route_count": macro.route_count,
            "macro_crossings": macro.crossings,
            "macro_bends": macro.bends,
            "macro_total_length": macro.total_length,
            "moved_stations": restored.moved_stations,
            "moved_atomic_nodes": restored.moved_atomic_nodes,
            "written_chains": restored.written_chains,
            "written_members": restored.written_members,
            "locally_repaired_chains": restored.locally_repaired_chains,
            "final_route_crossings": restored.route_crossings,
            "final_route_bends": restored.route_bends,
            "final_route_total_length": restored.route_total_length,
        }
        metrics.update(orientation_info)
        warnings = list(dict.fromkeys((*restoration.warnings, *validation.warnings)))
        if orientation_info.get("orientation_error"):
            warnings.append("朝向候选未通过，已保留均衡布局：" + orientation_info["orientation_error"])
        result = {
            "schema_version": SCHEMA_VERSION,
            "operation_id": OPERATION_ID,
            "request_id": request["request_id"],
            "provider": "layout",
            "status": "completed",
            "artifact": {"path": str(artifact), "media_type": "image/svg+xml"},
            "validation": {"ok": True, "warnings": warnings},
            "metrics": metrics,
        }
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        progress.send("全局布局优化完成", 100, "complete")
        emit("result", **result)
        return 0
    except Exception as error:
        emit("error", message=str(error) or type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
