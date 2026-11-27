"""Read-only source and plain-text document viewer."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel, QPlainTextEdit

from .documents import BaseDocument
from .files import decode_text


TEXT_PREVIEW_BYTE_LIMIT = 4 * 1024 * 1024
_DECODE_TAIL_BYTES = 4


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size:,} 字节"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _decode_preview(raw: bytes, encoding: str | None, truncated: bool):
    """Decode a bounded prefix without treating a split final character as damage."""
    if not truncated:
        return decode_text(raw, encoding), len(raw)

    if encoding:
        candidates: tuple[str | None, ...] = (encoding,)
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")):
        candidates = (None,)
    else:
        # Preserve decode_text's normal UTF-8-first policy while trying trimmed
        # prefixes before falling back to GB18030.
        candidates = ("utf-8", "gb18030")

    last_error: Exception | None = None
    for candidate in candidates:
        for trim in range(_DECODE_TAIL_BYTES + 1):
            sample = raw if trim == 0 else raw[:-trim]
            try:
                return decode_text(sample, candidate), len(sample)
            except UnicodeError as error:
                last_error = error
    if last_error is not None:
        raise last_error
    return decode_text(raw, encoding), len(raw)


def _encoded_line_separator(encoding: str, newline: str, raw_prefix: bytes) -> bytes:
    character = "\n" if newline != "\r" else "\r"
    normalized = encoding.lower().replace("_", "-")
    if normalized in {"utf-16", "utf16"}:
        codec = "utf-16-be" if raw_prefix.startswith(b"\xfe\xff") else "utf-16-le"
        return character.encode(codec)
    if normalized.startswith("utf-16-be"):
        return character.encode("utf-16-be")
    if normalized.startswith("utf-16-le"):
        return character.encode("utf-16-le")
    return character.encode("ascii")


def _count_file_lines(path: Path, separator: bytes, job) -> int:
    count = 0
    carry = b""
    overlap = max(0, len(separator) - 1)
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            job.check()
            data = carry + chunk
            count += data.count(separator)
            carry = data[-overlap:] if overlap else b""
    return count + 1


class TextDocument(BaseDocument):
    """Bounded, read-only viewer for code, configuration, logs and text data."""

    kind = "文本"

    def __init__(self, path=None, parent=None):
        super().__init__(Path(path) if path else None, parent)
        self.read_only = True
        self.encoding = "utf-8"
        self.newline = "\n"
        self.file_size = 0
        self.total_line_count = 1
        self.preview_line_count = 1
        self.preview_byte_count = 0
        self.preview_truncated = False

        self.preview_notice = QLabel()
        self.preview_notice.setObjectName("DocumentNotice")
        self.preview_notice.setWordWrap(True)
        self.preview_notice.hide()
        self.layout.addWidget(self.preview_notice)

        self.editor = QPlainTextEdit(self)
        self.editor.setFont(QFont("Consolas", 11))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.setReadOnly(True)
        self.editor.setPlaceholderText("文件内容为空。")
        self.layout.addWidget(self.editor, 1)

        if self.path:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self.reload)
        else:
            self.loaded = True
            self.update_info()

    def update_info(self) -> None:
        if self.preview_truncated:
            self.info.setText(
                f"大文件只读预览  ｜  {self.encoding.upper()}  ｜  "
                f"{_format_size(self.file_size)}、{self.total_line_count:,} 行  ｜  "
                f"显示前 {_format_size(self.preview_byte_count)}、"
                f"{self.preview_line_count:,} 行"
            )
        else:
            self.info.setText(
                f"只读文本  ｜  {self.encoding.upper()}  ｜  "
                f"{_format_size(self.file_size)}  ｜  {self.total_line_count:,} 行"
            )

    def reload(self, encoding=None):
        if not self.path:
            return
        path = self.path

        def read(job):
            file_size = path.stat().st_size
            with path.open("rb") as stream:
                raw = stream.read(TEXT_PREVIEW_BYTE_LIMIT)
            job.check()
            truncated = file_size > len(raw)
            decoded, displayed_bytes = _decode_preview(raw, encoding, truncated)
            preview_lines = decoded.text.count("\n") + 1
            if truncated:
                separator = _encoded_line_separator(decoded.encoding, decoded.newline, raw)
                total_lines = _count_file_lines(path, separator, job)
            else:
                total_lines = preview_lines
            return decoded, file_size, displayed_bytes, preview_lines, total_lines, truncated

        def receive(result):
            decoded, file_size, displayed_bytes, preview_lines, total_lines, truncated = result
            self.encoding = decoded.encoding
            self.newline = decoded.newline
            self.file_size = file_size
            self.preview_byte_count = displayed_bytes
            self.preview_line_count = preview_lines
            self.total_line_count = total_lines
            self.preview_truncated = truncated
            self.editor.setPlainText(decoded.text)
            self.editor.document().setModified(False)
            self.editor.setReadOnly(True)
            if truncated:
                self.preview_notice.setText(
                    f"为保持界面流畅，仅显示文件开头最多 "
                    f"{_format_size(TEXT_PREVIEW_BYTE_LIMIT)}；复制、全选和查找仅作用于当前预览。"
                )
                self.preview_notice.show()
            else:
                self.preview_notice.hide()
            self.update_info()

        self.start_load(read, receive)

    def save(self, target=None, overwrite_external=False):
        raise PermissionError("文本查看器为只读模式，不能保存文件。")

    def supported_actions(self):
        if not self.loaded or self.busy:
            return set()
        return {"copy", "select_all", "find", "reload", "encoding"}

    def perform_edit(self, action):
        method = {"select_all": "selectAll"}.get(action, action)
        if action in self.supported_actions() and hasattr(self.editor, method):
            getattr(self.editor, method)()

    def find_text(self, text):
        if not text or not self.loaded or self.busy:
            return
        if not self.editor.find(text):
            cursor = self.editor.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            self.editor.setTextCursor(cursor)
            if not self.editor.find(text):
                self.message.emit("未找到：" + text)
        self.editor.setFocus()
