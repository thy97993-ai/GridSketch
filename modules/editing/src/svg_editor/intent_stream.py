"""OpenAI-compatible streaming response decoding; no editing policy."""
from __future__ import annotations

import json

def parse_sse_event_line(line: str) -> dict[str, object]:
    """Parse one OpenAI-compatible SSE line without losing its stop reason."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return {
            "content": "",
            "reasoning": "",
            "done": False,
            "finish_reason": "",
            "sse": False,
        }
    payload = stripped[5:].strip()
    if payload == "[DONE]":
        return {
            "content": "",
            "reasoning": "",
            "done": True,
            "finish_reason": "",
            "sse": True,
        }
    data = json.loads(payload)
    choices = data.get("choices", []) if isinstance(data, dict) else []
    if not choices:
        return {
            "content": "",
            "reasoning": "",
            "done": False,
            "finish_reason": "",
            "sse": True,
        }
    delta = choices[0].get("delta", {}) or {}
    return {
        "content": str(delta.get("content") or ""),
        "reasoning": str(delta.get("reasoning_content") or ""),
        "done": False,
        "finish_reason": str(choices[0].get("finish_reason") or ""),
        "sse": True,
    }


def parse_sse_data_line(line: str) -> tuple[str, str, bool]:
    """Return (answer delta, reasoning delta, done) for one OpenAI SSE line."""
    event = parse_sse_event_line(line)
    return str(event["content"]), str(event["reasoning"]), bool(event["done"])
