"""Provider-described parameter editor; no algorithm imports or defaults here."""
from __future__ import annotations

import json
import math
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QDialogButtonBox, QComboBox, QStackedWidget,
    QWidget, QFormLayout, QDoubleSpinBox, QSpinBox, QLineEdit, QLabel, QScrollArea, QMessageBox)
from .files import REPO_ROOT, atomic_write

USER_CONFIG = REPO_ROOT / "frontend/config/svg_layout.user.json"


class ParameterNumber(QDoubleSpinBox):
    def textFromValue(self, value):
        text = self.locale().toString(value, 'f', self.decimals())
        return text.rstrip('0').rstrip(self.locale().decimalPoint()) or '0'


def effective_parameters(metadata):
    values = dict(metadata["defaults"])
    if USER_CONFIG.exists():
        overrides = json.loads(USER_CONFIG.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("用户参数配置必须是 JSON 对象")
        unknown = set(overrides) - set(values)
        if unknown:
            raise ValueError("用户配置包含当前算法不支持的参数：" + ", ".join(sorted(unknown)))
        values.update(overrides)
    return validate_parameters(metadata, values)


def validate_parameters(metadata, values):
    for item in metadata["parameters"]:
        value = values[item["key"]]
        numbers = value if item["type"] == "list" else [value]
        if not isinstance(numbers, list) or not numbers:
            raise ValueError(item["label"] + "必须为非空数值列表")
        for number in numbers:
            if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number):
                raise ValueError(item["label"] + "必须为有限数值")
            if item["type"] == "int" and not isinstance(number, int):
                raise ValueError(item["label"] + "必须为整数")
            lower = item.get("minimum")
            if lower is not None and (number < lower or (item.get("exclusive_minimum") and number == lower)):
                raise ValueError(item["label"] + "低于允许范围")
            if item.get("maximum") is not None and number > item["maximum"]:
                raise ValueError(item["label"] + "超过允许范围")
        if item.get("strictly_increasing") and any(a >= b for a, b in zip(numbers, numbers[1:])):
            raise ValueError(item["label"] + "必须严格递增")
    return values


class LayoutSettingsDialog(QDialog):
    def __init__(self, metadata, parent=None):
        super().__init__(parent)
        self.setWindowTitle("标准化美化参数")
        self.resize(700, 650)
        self.metadata = metadata
        self.fields = {}
        layout = QVBoxLayout(self)
        note = QLabel("默认值沿用当前算法。修改后用于后续处理，不改变已生成结果。\n数值容差会影响几何判断，请谨慎调整。")
        note.setWordWrap(True)
        layout.addWidget(note)
        category = QComboBox()
        category.setAccessibleName("参数分类")
        layout.addWidget(category)
        tabs = QStackedWidget()
        category.currentIndexChanged.connect(tabs.setCurrentIndex)
        layout.addWidget(tabs, 1)
        groups = {}
        for item in metadata["parameters"]:
            group = item.get("group", "参数")
            if group not in groups:
                page = QWidget()
                form = QFormLayout(page)
                form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(page)
                tabs.addWidget(scroll)
                category.addItem(group)
                groups[group] = form
            kind = item["type"]
            if kind == "list":
                field = QLineEdit()
                field.setPlaceholderText("例如 0.5, 1, 1.5, 2")
            elif kind == "int":
                field = QSpinBox()
                field.setRange(int(item.get("minimum", 0)), int(item.get("maximum", 2147483647)))
            else:
                field = ParameterNumber()
                field.setDecimals(10)
                field.setRange(float(item.get("minimum", 0)), float(item.get("maximum", 1e9)))
                field.setSingleStep(max(float(item["default"]) / 10, 1e-10))
            field.setToolTip(item.get("description", "") + "\n" + item["key"])
            label = QLabel(item.get("label", item["key"]))
            label.setWordWrap(True)
            label.setToolTip(field.toolTip())
            groups[group].addRow(label, field)
            description = QLabel(item.get("description", ""))
            description.setWordWrap(True)
            groups[group].addRow("", description)
            self.fields[item["key"]] = (field, kind)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存参数")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setText("恢复默认")
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: self._populate(metadata["defaults"]))
        layout.addWidget(buttons)
        self._populate(effective_parameters(metadata))

    def _populate(self, values):
        for key, (field, kind) in self.fields.items():
            if kind == "list":
                field.setText(", ".join(str(value) for value in values[key]))
            else:
                field.setValue(values[key])

    def _save(self):
        try:
            values = {}
            for key, (field, kind) in self.fields.items():
                values[key] = [float(v.strip()) for v in field.text().split(",")] if kind == "list" else field.value()
            validate_parameters(self.metadata, values)
            USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(USER_CONFIG, json.dumps(values, ensure_ascii=False, indent=2).encode("utf-8"))
            self.accept()
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "参数未保存", str(error))
