"""Placeholder for files delegated to the operating system."""
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout

from .documents import BaseDocument


class UnsupportedDocument(BaseDocument):
    kind = "外部文件"
    external_only = True
    open_external_requested = Signal(str)

    def __init__(self, path, parent=None):
        super().__init__(Path(path), parent)
        self.read_only = True
        self.loaded = True
        suffix = self.path.suffix.upper().lstrip(".") or "未知"
        self.info.setText(f"{suffix} 文件 · 工作台不读取文件内容")
        self.layout.addStretch(1)

        card = QFrame(self)
        card.setObjectName("UnsupportedFileCard")
        card.setMaximumWidth(680)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(42, 36, 42, 38)
        card_layout.setSpacing(14)
        title = QLabel("该文件类型无法在工作台中显示", card)
        title.setObjectName("UnsupportedFileTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        description = QLabel("工作台会将文件交由系统默认应用处理，不会读取、修改或保存此文件。", card)
        description.setObjectName("UnsupportedFileDescription")
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        description.setWordWrap(True)
        self.file_label = QLabel(f"{self.path.name}\n{self.path}", card)
        self.file_label.setObjectName("UnsupportedFilePath")
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.file_label.setWordWrap(True)
        self.file_label.setMinimumHeight(88)
        self.external_status = QLabel(card)
        self.external_status.setObjectName("UnsupportedFileStatus")
        self.external_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.open_button = QPushButton("再次使用系统默认应用打开", card)
        self.open_button.clicked.connect(lambda: self.open_external_requested.emit(str(self.path)))
        card_layout.addWidget(title)
        card_layout.addWidget(description)
        card_layout.addWidget(self.file_label)
        card_layout.addWidget(self.external_status)
        card_layout.addWidget(self.open_button, alignment=Qt.AlignmentFlag.AlignCenter)
        self.layout.addWidget(card, alignment=Qt.AlignmentFlag.AlignCenter)
        self.layout.addStretch(2)

    def set_external_result(self, opened):
        self.external_status.setText(
            "已调用系统默认应用。" if opened
            else "未能调用系统默认应用；可能尚未关联可打开此类型的程序。"
        )
        self.external_status.setProperty("error", not opened)
        self.external_status.style().unpolish(self.external_status)
        self.external_status.style().polish(self.external_status)

    def supported_actions(self):
        return set()

    def reload(self, encoding=None):
        del encoding
        self.open_external_requested.emit(str(self.path))

    def save(self, target=None, overwrite_external=False):
        del target, overwrite_external
        raise ValueError("该文件由系统默认应用处理，不能从工作台保存。")
