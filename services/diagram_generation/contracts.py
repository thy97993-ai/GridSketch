"""JSON contract shared by the desktop transport and generation service."""
from __future__ import annotations

from copy import deepcopy
from os import PathLike
from uuid import UUID, uuid4

SCHEMA_VERSION = 1
KINDS = ("single_line", "tie_relation", "station_total", "supply_trace")
ACTIONS = ("describe", "datasets", "targets", "generate")


def make_request(action: str, **fields) -> dict:
    request = {**deepcopy(fields), "schema_version": SCHEMA_VERSION,
               "request_id": str(uuid4()), "action": action}
    validate_request(request)
    return request


def validate_request(request: dict) -> None:
    if not isinstance(request, dict) or request.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("不支持的接线图生成接口版本")
    if request.get("action") not in ACTIONS:
        raise ValueError("不支持的生成服务操作")
    try:
        UUID(request["request_id"])
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError("生成请求缺少有效编号") from exc
    if request["action"] == "datasets":
        if "scan_root" in request and request["scan_root"] is not None and not isinstance(
            request["scan_root"], (str, PathLike)
        ):
            raise ValueError("数据版本扫描目录必须为路径")
        if "include_other_snapshots" in request and not isinstance(
            request["include_other_snapshots"], bool
        ):
            raise ValueError("include_other_snapshots 必须为布尔值")
    if request["action"] in ("targets", "generate"):
        if request.get("kind") not in KINDS:
            raise ValueError("请选择有效的接线图类型")
        if not isinstance(request.get("source"), dict):
            raise ValueError("请选择数据版本")
    if request["action"] == "generate":
        if not isinstance(request.get("target"), str) or not request["target"].strip():
            raise ValueError("请选择生成对象")
        if not isinstance(request.get("parameters", {}), dict):
            raise ValueError("生成参数必须为配置对象")
    if request["action"] == "targets" and "query" in request:
        if request.get("kind") != "supply_trace" or not isinstance(request["query"], dict):
            raise ValueError("分级对象查询仅适用于电源追溯")
