"""Read-only Markdown source and rendered preview document."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QTextBrowser, QTabWidget, QVBoxLayout, QWidget

from .text_document import TextDocument, _format_size


class MarkdownDocument(TextDocument):
    """Markdown preview with a read-only source tab and safe link dispatch."""

    kind = "Markdown"
    _EXTERNAL_SCHEMES = {"http", "https", "mailto"}

    def __init__(self, path=None, parent=None):
        super().__init__(path, parent)

        self.layout.removeWidget(self.editor)
        self.tabs = QTabWidget(self)

        self.preview = QTextBrowser(self.tabs)
        self.preview.setOpenLinks(False)
        self.preview.setOpenExternalLinks(False)
        self.preview.setReadOnly(True)
        self.preview.anchorClicked.connect(self._open_link)
        self.tabs.addTab(self.preview, "预览")

        source_page = QWidget(self.tabs)
        source_layout = QVBoxLayout(source_page)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.addWidget(self.editor)
        self.tabs.addTab(source_page, "源码")
        self.layout.addWidget(self.tabs, 1)

        self.tabs.currentChanged.connect(lambda _index: self.update_info())
        self.editor.textChanged.connect(self._render_markdown)
        self._set_base_url()
        self._render_markdown()

    def _set_base_url(self) -> None:
        if not self.path:
            self._base_url = QUrl()
            return
        directory = str(self.path.parent) + os.sep
        self._base_url = QUrl.fromLocalFile(directory)
        self.preview.document().setBaseUrl(self._base_url)

    def _render_markdown(self) -> None:
        if not hasattr(self, "preview"):
            return
        self._set_base_url()
        self.preview.setMarkdown(self.editor.toPlainText())
        self.preview.document().setBaseUrl(self._base_url)

    def _open_link(self, url: QUrl) -> None:
        if url.hasFragment() and not url.path() and not url.scheme():
            self.preview.scrollToAnchor(url.fragment())
            return

        resolved = self._base_url.resolved(url) if url.isRelative() else url
        scheme = resolved.scheme().lower()
        if scheme == "file":
            target = Path(resolved.toLocalFile())
            if not target.exists():
                self.message.emit("链接目标不存在：" + str(target))
                return
        elif scheme not in self._EXTERNAL_SCHEMES:
            self.message.emit("出于安全考虑，未打开该链接类型：" + (scheme or "未知"))
            return

        if not QDesktopServices.openUrl(resolved):
            self.message.emit("无法使用系统默认应用打开链接：" + resolved.toString())

    def update_info(self) -> None:
        view = "渲染预览" if getattr(self, "tabs", None) is None or self.tabs.currentIndex() == 0 else "只读源码"
        if self.preview_truncated:
            self.info.setText(
                f"Markdown {view}（文件开头预览）  ｜  {self.encoding.upper()}  ｜  "
                f"{_format_size(self.file_size)}、{self.total_line_count:,} 行  ｜  "
                f"显示前 {_format_size(self.preview_byte_count)}、{self.preview_line_count:,} 行"
            )
        else:
            self.info.setText(
                f"Markdown {view}  ｜  {self.encoding.upper()}  ｜  "
                f"{_format_size(self.file_size)}  ｜  {self.total_line_count:,} 行"
            )

    def reload(self, encoding=None):
        self._set_base_url() if hasattr(self, "preview") else None
        super().reload(encoding)

    def supported_actions(self):
        return super().supported_actions()

    def _active_view(self):
        return self.preview if self.tabs.currentIndex() == 0 else self.editor

    def perform_edit(self, action):
        method = {"select_all": "selectAll"}.get(action, action)
        view = self._active_view()
        if action in self.supported_actions() and hasattr(view, method):
            getattr(view, method)()

    def find_text(self, text):
        if not text or not self.loaded or self.busy:
            return
        view = self._active_view()
        if not view.find(text):
            cursor = view.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            view.setTextCursor(cursor)
            if not view.find(text):
                self.message.emit("未找到：" + text)
        view.setFocus()
