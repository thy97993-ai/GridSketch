"""Configuration contract for the optional optional LLM intent service."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse


from grid_runtime.paths import application_root, config_path

DEFAULT_CONFIG_PATH = config_path("llm_api.json", source_relative="frontend/config/llm_api.json")


class LlmSettingsError(ValueError):
    """Raised when the packaged LLM configuration is missing or invalid."""


def validate_base_url(value: str) -> str:
    base_url = value.strip()
    parsed_url = urlparse(base_url)
    local_http = parsed_url.scheme == "http" and parsed_url.hostname in {
        "127.0.0.1",
        "::1",
        "localhost",
    }
    if parsed_url.scheme != "https" and not local_http:
        raise LlmSettingsError("远程 base_url 必须使用 https；仅本机回环服务允许 http")
    if not parsed_url.netloc:
        raise LlmSettingsError("base_url 缺少有效主机名")
    return base_url


@dataclass(frozen=True)
class LlmApiSettings:
    config_path: Path
    provider: str
    base_url: str
    model: str
    api_key_file: str
    request_timeout_ms: int
    temperature: float | None
    max_tokens: int | None

    def resolve_key_path(self, value: str | None = None) -> Path:
        raw = (value if value is not None else self.api_key_file).strip()
        if not raw:
            raise LlmSettingsError("API Key 文件路径为空")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.config_path.parent / candidate
        return candidate.resolve()

    def read_api_key(self, value: str | None = None) -> str:
        path = self.resolve_key_path(value)
        try:
            key = path.read_text(encoding="utf-8-sig").strip()
        except FileNotFoundError as exc:
            raise LlmSettingsError(f"未找到 API Key 文件：{path}") from exc
        except OSError as exc:
            raise LlmSettingsError(f"无法读取 API Key 文件：{path}（{exc}）") from exc
        if not key:
            raise LlmSettingsError(f"API Key 文件为空：{path}")
        if "\n" in key or "\r" in key:
            raise LlmSettingsError("API Key 文件只能包含一行密钥")
        return key


def _optional_number(data: dict[str, Any], name: str, *, integer: bool = False):
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LlmSettingsError(f"{name} 必须是数字或 null")
    if integer:
        value = int(value)
        if value <= 0:
            raise LlmSettingsError(f"{name} 必须大于 0")
    return value


def load_llm_settings(path: str | Path | None = None) -> LlmApiSettings:
    config_path = Path(path).resolve() if path is not None else DEFAULT_CONFIG_PATH.resolve()
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LlmSettingsError(f"未找到大模型配置文件：{config_path}") from exc
    except json.JSONDecodeError as exc:
        raise LlmSettingsError(f"大模型配置文件不是有效 JSON：{exc}") from exc
    except OSError as exc:
        raise LlmSettingsError(f"无法读取大模型配置文件：{config_path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise LlmSettingsError("大模型配置文件根节点必须是对象")
    if data.get("schema_version") != 1:
        raise LlmSettingsError("不支持的大模型配置版本，当前只接受 schema_version=1")

    provider = str(data.get("provider", "")).strip()
    base_url = str(data.get("base_url", "")).strip()
    model = str(data.get("model", "")).strip()
    api_key_file = str(data.get("api_key_file", "")).strip()
    missing = [
        name
        for name, value in (
            ("provider", provider),
            ("base_url", base_url),
            ("model", model),
            ("api_key_file", api_key_file),
        )
        if not value
    ]
    if missing:
        raise LlmSettingsError("大模型配置缺少字段：" + "、".join(missing))
    base_url = validate_base_url(base_url)

    timeout_seconds = data.get("request_timeout_seconds", 90)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise LlmSettingsError("request_timeout_seconds 必须是数字")
    if not 1 <= float(timeout_seconds) <= 600:
        raise LlmSettingsError("request_timeout_seconds 必须在 1 到 600 秒之间")

    temperature = _optional_number(data, "temperature")
    if temperature is not None and not 0 <= float(temperature) <= 2:
        raise LlmSettingsError("temperature 必须在 0 到 2 之间")
    max_tokens = _optional_number(data, "max_tokens", integer=True)

    return LlmApiSettings(
        config_path=config_path,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_file=api_key_file,
        request_timeout_ms=int(float(timeout_seconds) * 1000),
        temperature=float(temperature) if temperature is not None else None,
        max_tokens=max_tokens,
    )


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "LlmApiSettings",
    "LlmSettingsError",
    "application_root",
    "load_llm_settings",
    "validate_base_url",
]
