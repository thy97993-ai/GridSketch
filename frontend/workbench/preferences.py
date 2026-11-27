"""Categorized settings dialog; additional pages can be registered here."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                              QHBoxLayout, QLabel, QListWidget, QStackedWidget,
                              QVBoxLayout, QWidget)

from .style import normalize_theme


class PreferencesDialog(QDialog):
    theme_applied = Signal(str)

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.setWindowTitle("配置")
        self.resize(600, 330)
        self.setMinimumSize(520, 300)
        layout = QVBoxLayout(self)
        content = QHBoxLayout()
        self.categories = QListWidget(self)
        self.categories.setFixedWidth(125)
        self.pages = QStackedWidget(self)
        content.addWidget(self.categories)
        content.addWidget(self.pages, 1)
        layout.addLayout(content, 1)

        general = QWidget(self)
        form = QFormLayout(general)
        self.theme_combo = QComboBox(general)
        self.theme_combo.addItem("浅色", "light")
        self.theme_combo.addItem("深色", "dark")
        self.theme_combo.setCurrentIndex(self.theme_combo.findData(normalize_theme(theme)))
        form.addRow("界面风格", self.theme_combo)
        note = QLabel("默认使用浅色。应用后立即生效，下次启动继续使用所选风格。", general)
        note.setWordWrap(True)
        form.addRow(note)
        self.add_page("常规", general)
        self.categories.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.categories.setCurrentRow(0)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                       | QDialogButtonBox.StandardButton.Apply
                                       | QDialogButtonBox.StandardButton.Cancel, self)
        for button, label in ((QDialogButtonBox.StandardButton.Ok, "确定"),
                              (QDialogButtonBox.StandardButton.Apply, "应用"),
                              (QDialogButtonBox.StandardButton.Cancel, "取消")):
            self.buttons.button(button).setText(label)
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.apply)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def add_page(self, title, page):
        self.categories.addItem(title)
        self.pages.addWidget(page)

    def apply(self):
        self.theme_applied.emit(self.theme_combo.currentData())

    def _accept(self):
        self.apply()
        self.accept()
