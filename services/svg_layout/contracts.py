"""Version 1 wire contract. No Qt or algorithm implementation dependencies."""
from __future__ import annotations

import base64
from uuid import uuid4

SCHEMA_VERSION = 1
OPERATION_ID = "svg.standardize"


def make_request(source_name: str, source_bytes: bytes, parameters: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "operation_id": OPERATION_ID,
        "request_id": str(uuid4()),
        "source_name": source_name,
        "source_base64": base64.b64encode(source_bytes).decode("ascii"),
        "parameters": dict(parameters),
    }


def read_source(request: dict) -> bytes:
    if request.get("schema_version") != SCHEMA_VERSION or request.get("operation_id") != OPERATION_ID:
        raise ValueError("不支持的 SVG 处理接口版本或操作")
    if not request.get("request_id") or not isinstance(request.get("parameters"), dict):
        raise ValueError("处理请求不完整")
    return base64.b64decode(request["source_base64"], validate=True)
