"""File operations shared by every document. No database or business operations."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from grid_runtime.paths import application_root

REPO_ROOT = application_root()
PROTECTED_ROOTS = (REPO_ROOT / "examples", REPO_ROOT / "output" / "diagrams")


class ExternalChangeError(OSError):
    pass


def is_protected(path: Path) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(root.resolve()) for root in PROTECTED_ROOTS)


def file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


@dataclass
class TextFile:
    text: str
    encoding: str
    newline: str


def decode_text(raw: bytes, encoding: str | None = None) -> TextFile:
    candidates = [encoding] if encoding else (
        ["utf-16"] if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else
        ["utf-8-sig"] if raw.startswith(b"\xef\xbb\xbf") else ["utf-8", "gb18030"]
    )
    for candidate in candidates:
        try:
            text = raw.decode(candidate, errors="strict")
        except UnicodeError:
            continue
        # Qt text editors use LF internally; retain the file's original newline convention.
        newline = "\r\n" if "\r\n" in text else "\r" if "\r" in text else "\n"
        return TextFile(text.replace("\r\n", "\n").replace("\r", "\n"), candidate, newline)
    raise UnicodeError("无法解码文件。请使用“按编码重新打开”指定文件编码；未替换或丢弃字符。")


def atomic_write(target: Path, data: bytes, expected_stamp=None, check_existing=False) -> None:
    target = target.expanduser().resolve()
    if is_protected(target):
        raise PermissionError("原始数据目录只读，请另存到工作目录。")
    if not target.parent.is_dir():
        raise FileNotFoundError("目标文件夹不存在，请选择已有文件夹。")
    if check_existing and file_stamp(target) != expected_stamp:
        raise ExternalChangeError("文件已被其他程序修改或移走，请重新加载或另存为。")
    fd, temporary = tempfile.mkstemp(prefix=".gridsketch-save-", suffix=target.suffix, dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if check_existing and file_stamp(target) != expected_stamp:
            raise ExternalChangeError("保存期间原文件发生变化，未覆盖，请另存为。")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
