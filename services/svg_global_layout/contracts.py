"""Versioned wire contract for the isolated global-layout process."""
from __future__ import annotations

import base64
from uuid import uuid4


SCHEMA_VERSION = 1
OPERATION_ID = "svg.global_layout"


def make_request(source_name: str, source_bytes: bytes) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "operation_id": OPERATION_ID,
        "request_id": str(uuid4()),
        "source_name": source_name,
        "source_base64": base64.b64encode(source_bytes).decode("ascii"),
    }


def read_source(request: dict) -> bytes:
    if (
        request.get("schema_version") != SCHEMA_VERSION
        or request.get("operation_id") != OPERATION_ID
    ):
        raise ValueError("不支持的全局布局接口版本或操作")
    if not request.get("request_id") or not request.get("source_name"):
        raise ValueError("全局布局请求不完整")
    return base64.b64decode(request["source_base64"], validate=True)
