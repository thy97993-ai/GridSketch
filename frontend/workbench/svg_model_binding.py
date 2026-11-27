"""Small UI-independent state adapter for joint SVG and SQL model editing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def model_defaults(feeder_id: str = "", voltage_type: str = "") -> dict[str, str | None]:
    """Translate optional workbench fields to the model service contract."""
    return {
        "FEEDER_ID": feeder_id.strip() or None,
        "VOLTAGE_TYPE": voltage_type.strip() or None,
    }


def next_version_directory(parent: str | Path) -> Path:
    """Return a fresh, predictable version child without creating it."""
    root = Path(parent).resolve()
    if not root.is_dir():
        raise ValueError("联合版本父目录不存在或不是文件夹")
    for number in range(1, 10000):
        candidate = root / f"version-{number:03d}"
        if not candidate.exists():
            return candidate
    raise ValueError("联合版本目录已达到数量上限")


def validate_bundle_result(value: Mapping[str, Any], target: str | Path) -> dict[str, Any]:
    """Validate only the fields needed to adopt a newly saved bundle."""
    if not isinstance(value, Mapping):
        raise ValueError("联合保存服务未返回结果")
    result = dict(value)
    missing = [key for key in ("svg_path", "manifest_path", "dataset_root", "version_id")
               if not result.get(key)]
    if missing:
        raise ValueError("联合保存结果缺少字段：" + "、".join(missing))
    target_dir = Path(target).resolve()
    svg_path = Path(result["svg_path"]).resolve()
    manifest_path = Path(result["manifest_path"]).resolve()
    if svg_path.parent != target_dir or manifest_path.parent != target_dir:
        raise ValueError("联合保存结果不在指定版本目录")
    if not svg_path.is_file() or not manifest_path.is_file():
        raise ValueError("联合保存结果文件不存在")
    result["svg_path"] = str(svg_path)
    result["manifest_path"] = str(manifest_path)
    result["dataset_root"] = str(Path(result["dataset_root"]).resolve())
    return result


@dataclass
class SvgModelBindingState:
    """Track service status and where the next joint version belongs."""

    status: dict[str, Any] = field(default_factory=lambda: {
        "bound": False,
        "dataset_root": None,
        "matched": 0,
        "unresolved": 0,
        "revision": 0,
        "changes": 0,
    })
    bundle_parent: Path | None = None
    saved_revision: int | None = None

    @property
    def bound(self) -> bool:
        return bool(self.status.get("bound"))

    def replace_status(self, value: Mapping[str, Any] | None) -> dict[str, Any]:
        merged = dict(self.status)
        if value:
            merged.update(dict(value))
        merged["bound"] = bool(merged.get("bound"))
        self.status = merged
        return dict(merged)

    def adopt_open_bundle(self, svg_path: str | Path) -> None:
        """A rebound bundle saves sibling versions under its bundle parent."""
        if self.bound:
            self.bundle_parent = Path(svg_path).resolve().parent.parent
            self.saved_revision = int(self.status.get("revision", 0))

    def accept_save(self, result: Mapping[str, Any], revision: int) -> None:
        manifest = Path(str(result["manifest_path"])).resolve()
        self.bundle_parent = manifest.parent.parent
        self.saved_revision = int(revision)

    def joint_dirty(self, revision: int, svg_dirty: bool) -> bool:
        return self.bound and (svg_dirty or self.saved_revision != int(revision))

    def label(self, revision: int = 0, svg_dirty: bool = False) -> str:
        if not self.bound:
            return "模型：未绑定"
        matched = int(self.status.get("matched") or 0)
        unresolved = int(self.status.get("unresolved") or 0)
        changes = int(self.status.get("changes") or 0)
        terminal_sides = int(self.status.get("unresolved_terminal_sides") or 0)
        suffix = " · 联合更改未保存" if self.joint_dirty(revision, svg_dirty) else " · 联合版本已保存"
        if self.saved_revision is None:
            suffix = " · 尚未保存联合版本"
        detail = f"匹配 {matched} · 未解析 {unresolved} · 模型变更 {changes}"
        if terminal_sides:
            detail += f" · 未解析端子侧 {terminal_sides}"
        return f"模型：已绑定 · {detail}{suffix}"
