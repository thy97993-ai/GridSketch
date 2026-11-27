"""layout engine provider: one disposable process per request, JSON-lines on stdout."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services import __doc__ as _services_bootstrap
from grid_runtime.paths import application_root
REPO = application_root()
# Only this provider process knows layout engine's legacy module layout.
sys.path.insert(0, str(REPO / "modules" / "layout"))
from services.svg_layout.contracts import read_source, SCHEMA_VERSION, OPERATION_ID


def emit(kind, **fields):
    print(json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.describe:
        from layout_config import load_config, parameter_schema
        emit("result", schema_version=SCHEMA_VERSION, operation_id=OPERATION_ID,
             provider="layout", defaults=load_config(), parameters=parameter_schema())
        return 0
    try:
        request = json.load(sys.stdin)
        source = read_source(request)
        output = Path(args.output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        config_path = output / "parameters.json"
        config_path.write_text(json.dumps(request["parameters"], ensure_ascii=False, indent=2), encoding="utf-8")
        os.environ["GRIDSKETCH_SVG_LAYOUT_CONFIG"] = str(config_path)
        from layout_config import load_config
        effective = load_config(config_path)
        config_path.write_text(json.dumps(effective, ensure_ascii=False, indent=2), encoding="utf-8")
        from svg_core import SvgDocument
        emit(
            "progress",
            message="正在解析 SVG 并准备拓扑缺陷修正",
            stage="prepare",
            percent=0,
        )
        document = SvgDocument.from_bytes(output / "source.svg", source)
        defects = document.correct_topology_defects()
        emit(
            "progress",
            message="拓扑缺陷修正完成，正在进行站内优化",
            stage="preflight",
            percent=25,
        )
        station = document.optimize_station_layout()
        emit(
            "progress",
            message="站内优化完成，正在优化布局",
            stage="station",
            percent=50,
        )
        conversion = document.optimize_layout()
        emit(
            "progress",
            message="优化布局完成，正在进行拓扑与端点校验",
            stage="layout",
            percent=75,
        )
        validation = document.validate()
        if not validation.ok:
            raise ValueError(validation.summary)
        emit(
            "progress",
            message="拓扑与端点校验完成",
            stage="validate",
            percent=100,
        )
        artifact = output / "result.svg"
        artifact.write_bytes(document.to_bytes())
        warnings = list(validation.warnings)
        warnings.extend(station.warnings)
        warnings.extend(conversion.external_routing.warnings)
        for name in ("symbol_warnings", "text_warnings"):
            warnings.extend(str(value) for value in getattr(conversion, name, ()))
        residuals = {name: [{"svg_id": item.endpoint.svg_id,
                             "object_ids": sorted(item.endpoint.object_ids),
                             "position": list(item.endpoint.point),
                             "kind": item.kind.value, "reason": item.reason.value}
                            for item in getattr(defects, name)]
                     for name in ("unresolved", "flying", "boundary_exits", "unsupported")}
        metrics = {key: getattr(conversion, key) for key in (
            "converted_primitives", "normalized_line_widths", "normalized_devices",
            "moved_text_labels", "resolved_text_overlaps", "remaining_text_overlaps", "skipped_chains")}
        metrics.update({
            "target_line_width": conversion.target_line_width,
            "duplicate_text_groups": conversion.text_deduplication.duplicate_groups,
            "suppressed_duplicate_texts": conversion.text_deduplication.suppressed_elements,
            "normalized_backgrounds": conversion.color_normalization.background_rectangles,
            "normalized_electrical_colors": conversion.color_normalization.electrical_lines,
            "normalized_station_colors": conversion.color_normalization.station_frames,
            "normalized_text_colors": conversion.color_normalization.text_elements,
            "removed_device_black_fills": conversion.color_normalization.device_black_fills_removed,
        })
        result = dict(schema_version=SCHEMA_VERSION, operation_id=OPERATION_ID,
                      request_id=request["request_id"], provider="layout", status="completed",
                      artifact={"path": str(artifact), "media_type": "image/svg+xml"},
                      validation={"ok": True, "warnings": list(dict.fromkeys(warnings))},
                      metrics=metrics, parameters=effective, residuals=residuals)
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        emit("result", **result)
        return 0
    except Exception as error:
        emit("error", message=str(error) or type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
