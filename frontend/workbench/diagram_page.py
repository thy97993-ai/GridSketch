"""Independent project selection and model-driven diagram generation."""
from copy import deepcopy
import json
from pathlib import Path
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox,
                              QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                              QPushButton, QVBoxLayout, QWidget)
from grid_runtime.paths import resource_path, application_root
from services.diagram_generation.discovery import load_project
from services.diagram_generation.service import export_bundle
from .diagram_generation_service import DiagramGenerationTask
from .navigation_catalog import DIAGRAM_TASKS


class DiagramGenerationPage(QWidget):
    state_changed = Signal()
    message = Signal(str)

    def __init__(self, settings, host, parent=None):
        super().__init__(parent)
        self.settings, self.host = settings, host
        self._tasks = set()
        self._result = None
        self._generation_task = None
        self._target_task = None
        self._closed = False
        outer = QVBoxLayout(self)
        intro = QLabel('选择示例项目或自己的 SQL 模型，生成 SVG 图纸。联络图和全站图另需项目中的联络关系文件。设备编辑请使用含连接信息的图纸。')
        intro.setWordWrap(True)
        outer.addWidget(intro)
        form = QFormLayout()
        outer.addLayout(form)
        self.kind_combo = QComboBox()
        for kind, _, label in DIAGRAM_TASKS:
            self.kind_combo.addItem(label, kind)
        form.addRow('图形类型', self.kind_combo)
        self.source_combo = QComboBox()
        sources = QHBoxLayout()
        sources.addWidget(self.source_combo, 1)
        for label, callback in [('项目文件…', self.choose_project), ('SQL 目录…', self.choose_sql), ('刷新示例', self.refresh_datasets)]:
            button = QPushButton(label)
            button.clicked.connect(callback)
            sources.addWidget(button)
        form.addRow('模型数据', sources)
        self.source_note = QLabel('正在读取示例项目…')
        self.source_note.setWordWrap(True)
        form.addRow('', self.source_note)
        self.target_combo = QComboBox()
        self.target_combo.setMinimumContentsLength(30)
        form.addRow('绘图对象', self.target_combo)
        parameters = QGroupBox('高级参数 JSON（可选）')
        parameters.setCheckable(True)
        parameters.setChecked(False)
        parameter_layout = QVBoxLayout(parameters)
        self.parameters = QPlainTextEdit('{}')
        self.parameters.setMaximumHeight(150)
        parameter_layout.addWidget(self.parameters)
        outer.addWidget(parameters)
        row = QHBoxLayout()
        self.generate_button = QPushButton('生成 SVG')
        self.cancel_button = QPushButton('取消')
        self.preview_button = QPushButton('打开结果')
        self.export_button = QPushButton('导出结果目录…')
        for button in (self.generate_button, self.cancel_button, self.preview_button, self.export_button):
            row.addWidget(button)
        row.addStretch(1)
        outer.addLayout(row)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        outer.addWidget(self.details, 1)
        self.generate_button.clicked.connect(self.generate)
        self.cancel_button.clicked.connect(self.cancel_generation)
        self.preview_button.clicked.connect(self.preview_result)
        self.export_button.clicked.connect(self.export_result)
        self.kind_combo.currentIndexChanged.connect(self.refresh_targets)
        self.source_combo.currentIndexChanged.connect(self.refresh_targets)
        self._sync()
        QTimer.singleShot(0, self.refresh_datasets)

    def _sync(self):
        generating = self._generation_task is not None
        self.generate_button.setEnabled(not generating and self.target_combo.currentIndex() >= 0)
        self.cancel_button.setEnabled(generating)
        self.kind_combo.setEnabled(not generating)
        self.source_combo.setEnabled(not generating)
        self.preview_button.setEnabled(self._result is not None)
        self.export_button.setEnabled(self._result is not None)
        self.state_changed.emit()

    def _request(self, action, receive, **fields):
        task = DiagramGenerationTask(self)
        self._tasks.add(task)
        task.progress.connect(self.message.emit)
        def succeeded(result):
            if not self._closed:
                receive(result)
        def failed(text):
            if not self._closed:
                self.details.setPlainText(text)
                self.message.emit(text)
        def finished():
            self._tasks.discard(task)
            if self._generation_task is task:
                self._generation_task = None
            if self._target_task is task:
                self._target_task = None
            if not self._closed:
                self._sync()
            task.deleteLater()
        task.succeeded.connect(succeeded)
        task.failed.connect(failed)
        task.finished.connect(finished)
        task.start(action, **fields)
        return task

    def refresh_datasets(self):
        if self._closed or self._generation_task is not None:
            return
        def received(result):
            previous = self.source_combo.currentData()
            self.source_combo.blockSignals(True)
            self.source_combo.clear()
            for source in result.get('datasets', []):
                self.source_combo.addItem(source['label'], source)
            if previous and self.source_combo.findText(previous['label']) < 0:
                self.source_combo.addItem(previous['label'], previous)
            self.source_combo.blockSignals(False)
            self.details.setPlainText('\n'.join(result.get('warnings', [])))
            self.refresh_targets()
        self._request('datasets', received)

    def choose_project(self):
        filename, _ = QFileDialog.getOpenFileName(self, '选择项目文件', str(resource_path('examples')), '项目文件 (*.json)')
        if not filename:
            return
        try:
            self._add_source(load_project(filename))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.message.emit(str(exc))

    def choose_sql(self):
        directory = QFileDialog.getExistingDirectory(self, '选择 SQL 模型目录')
        if directory:
            root = Path(directory)
            self._add_source({'id': str(root), 'label': root.name, 'dataset_dir': str(root),
                              'run_id': root.name, 'snapshot_id': 'working'})

    def _add_source(self, source):
        self.source_combo.addItem(source['label'], source)
        self.source_combo.setCurrentIndex(self.source_combo.count() - 1)

    def refresh_targets(self, *_):
        if self._closed or self._generation_task is not None:
            return
        if self._target_task is not None:
            self._target_task.cancel()
        self.target_combo.clear()
        source = self.source_combo.currentData()
        if not source:
            self._sync()
            return
        self.source_note.setText(source.get('dataset_dir', ''))
        kind = self.kind_combo.currentData()
        selected_id = source.get('id')
        self.details.setPlainText('正在读取绘图对象…')
        def received(result):
            current = self.source_combo.currentData() or {}
            if self.kind_combo.currentData() != kind or current.get('id') != selected_id:
                return
            for target in result.get('targets', []):
                self.target_combo.addItem(str(target.get('label') or target.get('name') or target['id']), target['id'])
            self.details.setPlainText(f'找到 {self.target_combo.count()} 个绘图对象。')
            self._sync()
        self._target_task = self._request('targets', received, source=source, kind=kind)
        self._sync()

    def set_route_kind(self, kind):
        index = self.kind_combo.findData(kind)
        if index < 0:
            return False
        self.kind_combo.setCurrentIndex(index)
        return True

    def generate(self):
        if self._generation_task is not None or self.target_combo.currentIndex() < 0:
            return
        try:
            parameters = json.loads(self.parameters.toPlainText())
            if not isinstance(parameters, dict):
                raise ValueError('参数必须为 JSON 对象')
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        self.details.setPlainText('正在生成图形…')
        def received(result):
            self._result = result
            self.details.setPlainText(json.dumps({key: result.get(key) for key in ('kind', 'target', 'svg_path', 'json_path', 'warnings')}, ensure_ascii=False, indent=2))
            self.message.emit('图形生成完成，可打开结果或导出。')
            self._sync()
        self._generation_task = self._request('generate', received, source=deepcopy(self.source_combo.currentData()),
                                               kind=self.kind_combo.currentData(), target=self.target_combo.currentData(), parameters=parameters)
        self._sync()

    def cancel_generation(self):
        if self._generation_task is not None:
            self._generation_task.cancel()
            self.details.setPlainText('已取消生成。')

    def preview_result(self):
        if self._result:
            self.host.open_path(self._result['svg_path'])

    def export_result(self):
        if not self._result:
            return
        directory = QFileDialog.getExistingDirectory(self, '选择导出位置', str(application_root()))
        if directory:
            try:
                self.message.emit('已导出：' + str(export_bundle(self._result, Path(directory))))
            except (OSError, ValueError) as exc:
                self.message.emit(str(exc))

    def prepare_close(self):
        if self._generation_task is not None:
            answer = QMessageBox.question(self, '退出', '图形仍在生成，取消并退出？')
            return answer == QMessageBox.StandardButton.Yes
        return True

    def set_theme(self, theme):
        pass

    def dispose(self):
        self._closed = True
        for task in list(self._tasks):
            task.dispose()
        self._tasks.clear()
