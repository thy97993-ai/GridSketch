"""Choose an independent project or a user-owned SQL model."""
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                              QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout)
from grid_runtime.paths import resource_path
from services.diagram_generation.discovery import discover_datasets
from .parameter_inputs import ParameterComboBox
from .svg_model_binding import model_defaults


class SvgModelPicker(QDialog):
    def __init__(self, parent=None, *, status=None, settings=None):
        super().__init__(parent)
        self.status = status or {}
        self.settings = settings if settings is not None else QSettings()
        self.setWindowTitle('模型设置' if self.status.get('bound') else '绑定 SQL 模型')
        self.resize(780, 300)
        outer = QVBoxLayout(self)
        form = QFormLayout()
        outer.addLayout(form)
        row = QHBoxLayout()
        self.selector = ParameterComboBox()
        row.addWidget(self.selector, 1)
        choose = QPushButton('选择 SQL 目录…')
        choose.clicked.connect(self._choose_sql)
        row.addWidget(choose)
        form.addRow('模型数据', row)
        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        form.addRow('读取位置', self.path_label)
        defaults = self.status.get('defaults', {})
        self.feeder = QLineEdit(defaults.get('FEEDER_ID') or '')
        self.voltage = QLineEdit(defaults.get('VOLTAGE_TYPE') or '')
        self.feeder.setPlaceholderText('可留空，从连接对象继承')
        self.voltage.setPlaceholderText('可留空，从连接对象继承')
        form.addRow('新增设备默认馈线 ID', self.feeder)
        form.addRow('默认电压等级代码', self.voltage)
        note = QLabel('请确认模型与当前图纸中的设备编号一致。示例编辑图不要求绑定模型；绑定后可保存图形与 SQL 的联合结果。')
        note.setWordWrap(True)
        outer.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('应用设置' if self.status.get('bound') else '绑定模型')
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        outer.addWidget(self.buttons)
        self.selector.currentIndexChanged.connect(self._changed)
        if self.status.get('bound'):
            self._add('当前绑定模型', self.status['dataset_root'])
            self.selector.setEnabled(False)
            choose.setEnabled(False)
        else:
            profiles, _ = discover_datasets(resource_path('examples'))
            for source in profiles:
                self._add(source['label'], source['dataset_dir'])
        self._changed()

    def _add(self, label, directory):
        self.selector.addItem(label, str(Path(directory).resolve()))

    def _changed(self, *_):
        directory = self.selector.currentData() or ''
        self.path_label.setText(directory or '请选择模型目录')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(directory))

    def _choose_sql(self):
        directory = QFileDialog.getExistingDirectory(self, '选择 SQL 模型目录')
        if directory:
            self._add(Path(directory).name, directory)
            self.selector.setCurrentIndex(self.selector.count() - 1)

    def values(self):
        return self.selector.currentData(), model_defaults(self.feeder.text(), self.voltage.text())
