from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import Signal, QTimer, QThreadPool
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QPlainTextEdit
from PySide6.QtGui import QFont, QTextDocument

from .files import is_protected, file_stamp, decode_text, atomic_write, ExternalChangeError
from .jobs import Job


class BaseDocument(QWidget):
    state_changed = Signal()
    message = Signal(str)
    kind = "文件"

    def __init__(self, path: Path | None = None, parent=None):
        super().__init__(parent)
        self.path = path.resolve() if path else None
        self.dirty = False
        self.read_only = is_protected(self.path) if self.path else False
        self.busy = False
        self.loaded = False
        self.error = ""
        self.stamp = file_stamp(self.path) if self.path else None
        self.jobs: list[Job] = []
        self._generation = 0
        self._disposed = False
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(12, 10, 12, 10)
        row = QHBoxLayout()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setObjectName("documentInfo")
        row.addWidget(self.info, 1)
        self.cancel_button = QPushButton("取消加载")
        self.cancel_button.clicked.connect(self.cancel_load)
        self.cancel_button.hide()
        row.addWidget(self.cancel_button)
        self.layout.addLayout(row)

    @property
    def title(self):
        return self.path.name if self.path else "未命名.sql"

    def mark_dirty(self, value=True):
        self.dirty = value
        self.state_changed.emit()

    def start_load(self, function, receive):
        self.cancel_load(silent=True)
        self._generation += 1
        generation = self._generation
        self.busy = True
        self.loaded = False
        self.error = ""
        loading_stamp = file_stamp(self.path) if self.path else None
        self.cancel_button.show()
        self.info.setText("正在加载…")
        self.state_changed.emit()
        job = Job(function)
        self.jobs.append(job)

        def valid():
            return not self._disposed and generation == self._generation

        def result(value):
            if valid():
                try:
                    if self.path and file_stamp(self.path) != loading_stamp:
                        raise ExternalChangeError("加载期间文件已被其他程序修改，请重新加载。")
                    receive(value)
                    self.loaded = True
                    self.dirty = False
                    self.stamp = loading_stamp
                except Exception as error:
                    failed(str(error))

        def failed(error):
            if valid():
                self.error = error
                self.info.setText("加载失败：" + error)
                self.message.emit("加载失败：" + error)

        def finished():
            if job in self.jobs:
                self.jobs.remove(job)
            if valid():
                self.busy = False
                self.cancel_button.hide()
                self.state_changed.emit()

        job.signals.result.connect(result)
        job.signals.failed.connect(failed)
        job.signals.progress.connect(lambda text: self.info.setText(text) if valid() else None)
        job.signals.finished.connect(finished)
        QThreadPool.globalInstance().start(job)

    def cancel_load(self, silent=False):
        for job in self.jobs:
            job.cancelled.set()
        self._generation += 1
        was_busy = self.busy
        self.busy = False
        self.cancel_button.hide()
        if was_busy and not silent:
            self.info.setText("已取消加载；可从“文件”菜单重新加载。")
            self.state_changed.emit()

    def dispose(self):
        self._disposed = True
        self.cancel_load(silent=True)

    def prepare_close(self):
        """Allow document-specific generated work to be exported before closing."""
        return True

    def supported_actions(self):
        return {"find"}

    def perform_edit(self, action):
        pass

    def find_text(self, text):
        pass

    def reload(self, encoding=None):
        raise NotImplementedError

    def save(self, target=None, overwrite_external=False):
        raise NotImplementedError

    def save_bytes(self, data, target=None, overwrite_external=False):
        if self.busy or not self.loaded:
            raise ValueError("文件尚未成功载入，不能保存。")
        target = Path(target).resolve() if target else self.path
        if target is None:
            raise ValueError("请先选择保存位置。")
        same = target == self.path
        atomic_write(target, data, self.stamp, same and not overwrite_external)
        self.path = target
        self.read_only = is_protected(target)
        self.stamp = file_stamp(target)
        self.dirty = False
        self.state_changed.emit()
        self.message.emit("已保存：" + str(target))


class TextDocument(BaseDocument):
    kind = "SQL"

    def __init__(self, path=None, parent=None):
        super().__init__(path, parent)
        self.encoding = "utf-8"
        self.newline = "\r\n"
        self.original_bytes = b""
        self.editor = QPlainTextEdit()
        self.editor.setFont(QFont("Consolas", 11))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.setPlaceholderText("在此编写 SQL 脚本。工作台仅编辑文件，不连接或执行数据库操作。")
        self.editor.setReadOnly(self.read_only)
        self.layout.addWidget(self.editor)
        self.editor.document().modificationChanged.connect(self.mark_dirty)
        self.state_changed.connect(lambda: self.editor.setReadOnly(self.read_only or self.busy or not self.loaded))
        if path:
            QTimer.singleShot(0, self.reload)
        else:
            self.loaded = True
            self.update_info()

    def update_info(self):
        mode = "原始数据 · 只读，另存后可编辑" if self.read_only else "工作文件 · 可编辑"
        self.info.setText(f"{mode}  ｜  {self.encoding.upper()}  ｜  离线 SQL 脚本")

    def reload(self, encoding=None):
        if not self.path:
            return
        path = self.path
        def read(job):
            raw = path.read_bytes()
            job.check()
            return decode_text(raw, encoding), raw
        def receive(result):
            data, self.original_bytes = result
            self.encoding, self.newline = data.encoding, data.newline
            self.editor.setPlainText(data.text)
            self.editor.document().setModified(False)
            self.editor.setReadOnly(self.read_only)
            self.update_info()
        self.start_load(read, receive)

    def save(self, target=None, overwrite_external=False):
        if target and Path(target).suffix.lower() != ".sql":
            raise ValueError("SQL 脚本请保存为 .sql 文件。")
        text = self.editor.toPlainText().replace("\n", self.newline)
        data = text.encode(self.encoding, errors="strict") if self.dirty else self.original_bytes
        self.save_bytes(data, target, overwrite_external)
        self.original_bytes = data
        self.editor.setReadOnly(self.read_only)
        self.editor.document().setModified(False)
        self.update_info()

    def supported_actions(self):
        values = {"copy", "select_all", "find", "save_as", "reload", "encoding"}
        if not self.read_only:
            values |= {"undo", "redo", "cut", "paste", "replace", "save"}
        return values if self.loaded and not self.busy else set()

    def perform_edit(self, action):
        method = {"select_all": "selectAll"}.get(action, action)
        if action in self.supported_actions() and hasattr(self.editor, method):
            getattr(self.editor, method)()

    def find_text(self, text):
        if not text:
            return
        if not self.editor.find(text):
            cursor = self.editor.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            self.editor.setTextCursor(cursor)
            if not self.editor.find(text):
                self.message.emit("未找到：" + text)
        self.editor.setFocus()

    def replace_text(self, old, new, replace_all=False):
        if self.read_only or not old:
            return 0
        cursor = self.editor.textCursor()
        cursor.beginEditBlock()
        count = 0
        if replace_all:
            cursor.movePosition(cursor.MoveOperation.Start)
            while True:
                match = self.editor.document().find(old, cursor)
                if match.isNull():
                    break
                match.insertText(new)
                cursor.setPosition(match.position())
                count += 1
        elif cursor.selectedText() == old:
            cursor.insertText(new)
            count = 1
        else:
            self.find_text(old)
        cursor.endEditBlock()
        return count
