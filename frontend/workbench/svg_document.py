"""Read-only SVG document and isolated browser-based viewer."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from grid_runtime.paths import application_root, resource_path, is_compiled
from typing import Any

from lxml import etree
from PySide6.QtCore import QEvent, QObject, QTimer, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestInfo,
    QWebEngineUrlRequestInterceptor,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QGroupBox,
    QComboBox,
    QInputDialog,
    QFileDialog,
    QMessageBox,
    QDialog,
    QPlainTextEdit,
    QProgressBar,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QToolButton,
    QSplitter,
    QTabWidget,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .documents import BaseDocument
from .files import atomic_write, REPO_ROOT, is_protected
from .svg_global_layout_service import GlobalLayoutTask
from .svg_layout_service import LayoutTask
from .layout_settings import LayoutSettingsDialog, effective_parameters
from .svg_editing import SvgEditingMixin


_EXTERNAL_URL_RE = re.compile(r"url\(\s*([^)]*?)\s*\)", re.IGNORECASE)
_IMPORT_RE = re.compile(r"@import\s+(?:url\([^)]*\)|['\"][^'\"]*['\"])\s*;?", re.IGNORECASE)


def _local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1] if "}" in name else name.split(":")[-1]


def _sanitize_css(value: str) -> tuple[str, int]:
    blocked = 0
    cleaned = _IMPORT_RE.sub("", value)
    if cleaned != value:
        blocked += 1

    def replace_url(match: re.Match[str]) -> str:
        nonlocal blocked
        target = match.group(1).strip().strip("'\"").strip()
        if target.startswith("#"):
            return match.group(0)
        blocked += 1
        return "none"

    return _EXTERNAL_URL_RE.sub(replace_url, cleaned), blocked


class _OfflineRequestInterceptor(QWebEngineUrlRequestInterceptor):
    """Keep the embedded viewer offline even if an SVG contains a missed URL."""

    def interceptRequest(self, info: QWebEngineUrlRequestInfo) -> None:  # noqa: N802 - Qt API
        if info.requestUrl().scheme().lower() not in {"file", "qrc", "data", "blob", "about"}:
            info.block(True)


class _SvgBridge(QObject):
    channel_ready = Signal()
    svg_loaded = Signal(bool, str)
    selected = Signal(str)
    zoom_changed = Signal(int)
    edit_command = Signal(str)
    context_requested = Signal(str, float, float)

    @Slot(str)
    def editCommand(self, command):
        self.edit_command.emit(command)

    @Slot(str, float, float)
    def editContext(self, uid, x, y):
        self.context_requested.emit(uid, x, y)

    @Slot()
    def ready(self) -> None:
        self.channel_ready.emit()

    @Slot(bool, str)
    def loaded(self, ok: bool, message: str = "") -> None:
        self.svg_loaded.emit(bool(ok), str(message))

    @Slot(str)
    def elementSelected(self, svg_id: str) -> None:  # noqa: N802 - WebChannel API
        self.selected.emit(str(svg_id))

    @Slot(int)
    def zoomChanged(self, percent: int) -> None:  # noqa: N802 - WebChannel API
        self.zoom_changed.emit(int(percent))


class SvgDocument(SvgEditingMixin, BaseDocument):
    """A non-editing SVG viewer that always saves the untouched source bytes."""

    kind = "SVG"
    handles_reload_confirmation = True
    business_route_requested = Signal(str)

    def __init__(self, path: str | Path, parent=None, *, business_mode: str | None = "both"):
        super().__init__(Path(path), parent)
        if business_mode not in {None, "both", "layout", "edit"}:
            raise ValueError("未知的 SVG 业务模式")
        self._business_mode = business_mode
        self.svg_bytes = b""
        self.layers: list[str] = []
        self.viewer_ready = False
        self._channel_ready = False
        self._page_loaded = False
        self._has_rendered = False
        self._pending_viewer_calls: list[tuple[str, tuple[Any, ...], Any]] = []
        self._layer_labels: dict[str, str] = {}
        self._layer_states: dict[str, bool] = {}
        self._details_by_id: dict[str, dict[str, Any]] = {}
        self._search_index: dict[str, list[str]] = {}
        self._selected_id = ""
        self._blocked_resources = 0
        self._layout_metadata = None
        self._metadata_task = None
        self._optimization = None
        self._global_layout = None
        self._source_parsed = None
        self._result_parsed = None
        self._result_bytes = None
        self._result_info = None
        self._global_result_parsed = None
        self._global_result_bytes = None
        self._global_result_info = None
        self._result_saved = True
        self._document_revision = 0
        self._init_editing()

        self._build_ui()
        self._build_web_view()
        self._connect_editing()
        self.message.connect(self._show_load_error)
        self.state_changed.connect(self._sync_layout_actions)
        QTimer.singleShot(0, self.reload)
        QTimer.singleShot(0, self._load_layout_metadata)

    def _build_ui(self) -> None:
        toolbar = QHBoxLayout()
        self.primary_toolbar = toolbar
        toolbar.setSpacing(5)
        self.layers_button = QPushButton("图层")
        self.layers_button.setCheckable(True)
        self.layers_button.setChecked(True)
        self.properties_button = QPushButton("属性")
        self.properties_button.setCheckable(True)
        self.properties_button.setChecked(True)
        for button, label in ((self.layers_button, "图层"), (self.properties_button, "属性")):
            button.setObjectName("svgPanelToggle")
            button.setText("✓ " + label)
            button.toggled.connect(lambda checked, b=button, name=label: b.setText(("✓ " if checked else "") + name))
            button.setToolTip("显示或隐藏" + label + "面板")
        zoom_out = QToolButton()
        zoom_in = QToolButton()
        content_button = QToolButton()
        fit_button = QToolButton()
        actual_button = QToolButton()
        for button, text, tip in ((zoom_out, "−", "缩小"), (zoom_in, "+", "放大"),
                                  (content_button, "适合内容", "缩放到图元内容范围"),
                                  (fit_button, "整张图纸", "显示完整图纸"),
                                  (actual_button, "100%", "恢复原始比例")):
            button.setText(text)
            button.setToolTip(tip)
        self.zoom_label = QLabel("—")
        self.zoom_label.setMinimumWidth(58)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (
            self.layers_button,
            self.properties_button,
        ):
            toolbar.addWidget(widget, 0, Qt.AlignmentFlag.AlignTop)
        self.layout.addLayout(toolbar)

        self.business_panel = QWidget(self)
        business_layout = QVBoxLayout(self.business_panel)
        business_layout.setContentsMargins(0, 0, 0, 0)
        business_layout.setSpacing(5)
        self.optimize_button = QPushButton("标准化美化")
        self.global_layout_button = QPushButton("全局布局优化")
        self.layout_settings_button = QToolButton()
        self.layout_settings_button.setText("参数设置")
        self.layout_cancel_button = QToolButton()
        self.layout_cancel_button.setText("取消处理")
        self.global_layout_cancel_button = QToolButton()
        self.global_layout_cancel_button.setText("取消全局布局")
        self.version_selector = QComboBox()
        self.version_selector.addItems(
            ["当前工作版本", "美化结果", "全局布局结果", "打开时版本"]
        )
        self.export_result_button = QToolButton()
        self.export_result_button.setText("导出结果")
        self.report_button = QToolButton()
        self.report_button.setText("处理说明")
        self._build_editing(toolbar)
        toolbar.removeWidget(self.edit_button)

        def business_entry(button: QPushButton, hint: str) -> tuple[QWidget, QLabel]:
            entry = QWidget(self)
            entry_layout = QVBoxLayout(entry)
            entry_layout.setContentsMargins(0, 0, 0, 0)
            entry_layout.setSpacing(1)
            button.setMaximumWidth(150)
            entry_layout.addWidget(button)
            label = QLabel(hint)
            label.setStyleSheet("color: #d32f2f;")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label_font = label.font()
            label_font.setPointSize(max(8, label_font.pointSize() - 1))
            label.setFont(label_font)
            entry_layout.addWidget(label)
            return entry, label

        self.layout_business_entry, self.layout_business_hint = business_entry(
            self.optimize_button, "图形工具 · 布局工具"
        )
        self.global_layout_business_entry, self.global_layout_business_hint = business_entry(
            self.global_layout_button, "仅用于绘图工具初步生成后的单线图"
        )
        self.global_layout_business_hint.setWordWrap(False)
        global_entry_width = max(
            220,
            self.global_layout_button.sizeHint().width(),
            self.global_layout_business_hint.sizeHint().width() + 16,
        )
        self.global_layout_business_entry.setFixedWidth(global_entry_width)
        self.global_layout_button.setFixedWidth(global_entry_width)
        self.edit_business_entry, self.edit_business_hint = business_entry(
            self.edit_button, "图形工具 · 编辑工具"
        )
        toolbar.addWidget(self.layout_business_entry, 0, Qt.AlignmentFlag.AlignTop)
        toolbar.addWidget(self.global_layout_business_entry, 0, Qt.AlignmentFlag.AlignTop)
        toolbar.addWidget(self.edit_business_entry, 0, Qt.AlignmentFlag.AlignTop)
        toolbar.addStretch(1)

        business_actions = QHBoxLayout()
        business_actions.setSpacing(5)
        self.version_selector.setMinimumWidth(110)
        self.version_selector.setMaximumWidth(170)
        for widget in (
            self.layout_settings_button,
            self.layout_cancel_button,
            self.global_layout_cancel_button,
            self.version_selector,
            self.export_result_button,
            self.report_button,
        ):
            business_actions.addWidget(widget)
        business_layout.addLayout(business_actions)
        self.layout.removeWidget(self.edit_tools)
        self.edit_tools.setParent(self.business_panel)
        business_layout.addWidget(self.edit_tools)
        self.layout_status = QLabel("正在准备标准化美化服务…")
        self.layout_status.setWordWrap(False)
        self.layout_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.layout_status.installEventFilter(self)
        business_actions.addWidget(self.layout_status, 1)
        self.global_layout_status = QLabel(
            "全局布局优化仅用于绘图工具初步生成后的单线图；原图和美化结果不会被覆盖。"
        )
        self.global_layout_status.setWordWrap(True)
        business_layout.addWidget(self.global_layout_status)
        self.layout_progress = QProgressBar(self.business_panel)
        self.layout_progress.setRange(0, 100)
        self.layout_progress.setValue(0)
        self.layout_progress.setFormat("当前处理进度：%p%")
        self.layout_progress.setAccessibleName("当前业务处理进度")
        business_layout.addWidget(self.layout_progress)
        self.layout.addWidget(self.business_panel)
        try:
            self.edit_button.clicked.disconnect(self._toggle_editing)
        except (RuntimeError, TypeError):
            pass
        self.optimize_button.clicked.connect(self._activate_layout_business)
        self.global_layout_button.clicked.connect(self._start_global_layout)
        self.edit_button.clicked.connect(self._activate_edit_business)
        self.layout_settings_button.clicked.connect(self._edit_layout_settings)
        self.layout_cancel_button.clicked.connect(self._cancel_optimization)
        self.global_layout_cancel_button.clicked.connect(self._cancel_global_layout)
        self.version_selector.currentIndexChanged.connect(self._display_version)
        self.export_result_button.clicked.connect(lambda: self.export_result())
        self.report_button.clicked.connect(self._show_layout_report)
        self._sync_layout_actions()
        self._sync_business_mode()

        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setObjectName("DocumentNotice")
        self.warning_label.hide()
        self.layout.addWidget(self.warning_label)

        self.layer_list = QListWidget()
        self.layer_list.setObjectName("svgLayerList")
        self.layer_list.itemChanged.connect(self._layer_changed)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.addWidget(QLabel("图层显示"))
        left_layout.addWidget(self.layer_list, 1)

        self.web_view = QWebEngineView()
        self.web_view.setObjectName("svgWebView")
        canvas = QWidget()
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(4)
        canvas_layout.addWidget(self.web_view, 1)
        view_controls = QHBoxLayout()
        view_controls.setSpacing(3)
        view_controls.addStretch(1)
        for widget in (zoom_out, self.zoom_label, zoom_in, content_button, fit_button, actual_button):
            view_controls.addWidget(widget)
        canvas_layout.addLayout(view_controls)

        self.object_properties = QScrollArea()
        self.object_properties.setObjectName("svgObjectProperties")
        self.object_properties.setWidgetResizable(True)
        self.object_properties.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        copy_properties = QToolButton()
        copy_properties.setText("复制全部属性")
        copy_properties.clicked.connect(lambda: self.perform_edit("copy"))
        right_layout.addWidget(copy_properties, 0, Qt.AlignmentFlag.AlignRight)
        right_layout.addWidget(self.object_properties, 1)
        self._show_object("")

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(8)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.addWidget(left)
        self.splitter.addWidget(canvas)
        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(right, "对象属性")
        self.splitter.addWidget(self.right_tabs)
        self.splitter.handle(2).setToolTip("左右拖动，调整右侧栏宽度")
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([220, 900, 280])
        self.layout.addWidget(self.splitter, 1)

        self.layers_button.toggled.connect(left.setVisible)
        self.properties_button.toggled.connect(self.right_tabs.setVisible)
        zoom_out.clicked.connect(lambda: self._viewer_call("zoomOut"))
        zoom_in.clicked.connect(lambda: self._viewer_call("zoomIn"))
        content_button.clicked.connect(lambda: self._viewer_call("fitContent"))
        fit_button.clicked.connect(lambda: self._viewer_call("fit"))
        actual_button.clicked.connect(lambda: self._viewer_call("actualSize"))

    def _build_web_view(self) -> None:
        # A parented profile is off-the-record, so SVG viewing leaves no persistent cache.
        self._profile = QWebEngineProfile(self)
        self._profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
        self._profile.setPersistentCookiesPolicy(
            QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies
        )
        self._request_interceptor = _OfflineRequestInterceptor(self._profile)
        self._profile.setUrlRequestInterceptor(self._request_interceptor)
        self._page = QWebEnginePage(self._profile, self.web_view)
        self.web_view.setPage(self._page)
        settings = self.web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)

        self.bridge = _SvgBridge(self)
        self.bridge.channel_ready.connect(self._channel_became_ready)
        self.bridge.svg_loaded.connect(self._svg_rendered)
        self.bridge.selected.connect(self._show_object)
        self.bridge.zoom_changed.connect(self._set_zoom_percent)
        self.web_channel = QWebChannel(self._page)
        self.web_channel.registerObject("bridge", self.bridge)
        self._page.setWebChannel(self.web_channel)
        self.web_view.loadFinished.connect(self._viewer_page_loaded)
        viewer = resource_path("frontend/viewer/viewer.html")
        self.web_view.setUrl(QUrl.fromLocalFile(str(viewer)))

    @Slot(bool)
    def _viewer_page_loaded(self, ok: bool) -> None:
        self._page_loaded = bool(ok)
        if not ok:
            self.viewer_ready = False
            self.message.emit("SVG 查看器页面加载失败。")
            self.state_changed.emit()

    @Slot()
    def _channel_became_ready(self) -> None:
        self._channel_ready = True
        from .style import current_theme
        self.set_theme(current_theme())
        pending, self._pending_viewer_calls = self._pending_viewer_calls, []
        for name, arguments, callback in pending:
            self._viewer_call(name, *arguments, callback=callback)

    def set_theme(self, theme):
        self._viewer_call("setTheme", theme)

    @Slot(bool, str)
    def _svg_rendered(self, ok: bool, message: str) -> None:
        self.viewer_ready = bool(ok)
        if ok:
            self._has_rendered = True
            self._update_info()
        else:
            self.error = message or "SVG 无法显示"
            self.info.setText("SVG 显示失败：" + self.error)
            self.message.emit("SVG 显示失败：" + self.error)
        self.state_changed.emit()

    def _viewer_call(self, name: str, *arguments: Any, callback=None) -> None:
        if not self._channel_ready:
            self._pending_viewer_calls.append((name, arguments, callback))
            return
        encoded = ",".join(json.dumps(value, ensure_ascii=False) for value in arguments)
        script = (
            f"window.svgViewer && window.svgViewer.{name}"
            f" ? window.svgViewer.{name}({encoded}) : null"
        )
        self.web_view.page().runJavaScript(script, callback or (lambda _value: None))

    def reload(self, encoding=None) -> None:
        del encoding
        if not self.path:
            return
        if not self._resolve_unsaved("重新加载将放弃内存中的更改。", allow_discard=True):
            return False
        self._leave_editing()
        self._edit_session = None
        self._document_revision += 1
        if self._optimization:
            self._optimization.cancel()
        if self._global_layout:
            self._global_layout.cancel()
        self._result_bytes = self._result_info = self._result_parsed = None
        self._global_result_bytes = self._global_result_info = self._global_result_parsed = None
        self._result_saved = True
        self.version_selector.blockSignals(True)
        self.version_selector.setCurrentIndex(0)
        self.version_selector.blockSignals(False)
        source = self.path
        preserve_viewport = self._has_rendered
        self.viewer_ready = False

        def read(job):
            raw = source.read_bytes()
            job.check()
            return raw, self._inspect_and_sanitize(raw)

        def receive(result) -> None:
            raw, parsed = result
            self.svg_bytes = raw
            self.versions.load(raw)
            self.read_only = not self.versions.is_working_copy or is_protected(self.path)
            self._source_parsed = parsed
            self._apply_display(parsed, preserve_viewport)

        self.start_load(read, receive)

    def _apply_display(self, parsed, preserve_viewport=True):
        display_text, self.layers, self._layer_labels, self._details_by_id, self._search_index, self._blocked_resources = parsed
        self._show_object("")
        self._populate_layers()
        self._set_warning()
        self._viewer_call("setSvg", display_text, preserve_viewport)
        for layer_id, visible in self._layer_states.items():
            self._viewer_call("setLayerVisible", layer_id, visible)
        self._update_info()

    def _load_layout_metadata(self):
        if self._disposed:
            return
        task = LayoutTask(self)
        self._metadata_task = task
        def ready(metadata):
            if not self._disposed:
                self._layout_metadata = metadata
                self.layout_status.setText("可生成标准化美化结果；处理在后台进行，原图保留。")
                self._sync_layout_actions()
        task.succeeded.connect(ready)
        task.failed.connect(lambda message: self.layout_status.setText("美化服务不可用：" + message))
        task.start()

    def _sync_layout_actions(self):
        layout_running = self._optimization is not None
        global_running = self._global_layout is not None
        running = layout_running or global_running
        self.optimize_button.setEnabled(bool(self._layout_metadata and self.loaded and not self.busy and not running))
        self.global_layout_button.setEnabled(bool(self.loaded and not self.busy and not running))
        self.layout_settings_button.setEnabled(bool(self._layout_metadata) and not running)
        self.layout_cancel_button.setVisible(layout_running)
        self.global_layout_cancel_button.setVisible(global_running)
        self.version_selector.setEnabled(self.loaded and not self.busy and not running and not self._edit_mode)
        self.version_selector.model().item(1).setEnabled(self._result_bytes is not None)
        self.version_selector.model().item(2).setEnabled(self._global_result_bytes is not None)
        selected_result = (
            self._result_bytes
            if self.version_selector.currentIndex() == 1
            else self._global_result_bytes
            if self.version_selector.currentIndex() == 2
            else None
        )
        self.export_result_button.setEnabled(
            selected_result is not None and not self.busy and not running and not self._edit_mode
        )
        self.report_button.setEnabled(
            self._result_info is not None and self.version_selector.currentIndex() == 1
        )
        self._sync_editing()
        self._sync_business_mode()

    @property
    def business_mode(self) -> str | None:
        return self._business_mode

    def set_business_mode(self, mode: str | None) -> bool:
        """Select a task route without replacing the SVG session or viewport."""
        if mode not in {None, "both", "layout", "edit"}:
            return False
        if mode == self._business_mode:
            self._sync_business_mode()
            return True
        if self.busy or self._optimization or self._global_layout or self._edit_jobs:
            self.message.emit("当前 SVG 处理尚未结束，暂不能切换任务模块。")
            return False
        if self.dirty and not self._resolve_unsaved("保存前不能切换标准化美化与设备编辑模块。"):
            self._sync_business_mode()
            return False
        if self._edit_mode and mode in {None, "layout"}:
            self._leave_editing()
        self._business_mode = mode
        self._sync_business_mode()
        self.state_changed.emit()
        return True

    def _activate_layout_business(self, _checked=False) -> None:
        if self._business_mode == "edit":
            self.business_route_requested.emit("layout")
            if self._business_mode != "layout":
                self._sync_business_mode()
                return
        self._start_optimization()

    def _activate_edit_business(self, _checked=False) -> None:
        if self._business_mode == "layout":
            self.business_route_requested.emit("edit")
            if self._business_mode != "edit":
                self._sync_editing()
                self._sync_business_mode()
                return
        self._toggle_editing()

    def _sync_business_mode(self) -> None:
        if not hasattr(self, "business_panel"):
            return
        mode = self._business_mode
        self.business_panel.setVisible(mode is not None)
        self.layout_business_hint.setVisible(mode is not None)
        self.global_layout_business_hint.setVisible(mode is not None)
        self.edit_business_hint.setVisible(mode is not None)
        self.layout_business_entry.setVisible(mode is not None)
        self.global_layout_business_entry.setVisible(mode is not None)
        self.edit_business_entry.setVisible(mode is not None)
        self.edit_tools.setVisible(mode is not None and self._edit_mode)

    def _edit_layout_settings(self):
        try:
            LayoutSettingsDialog(self._layout_metadata, self).exec()
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "无法读取参数", str(error))

    def _start_optimization(self):
        if self._optimization or self._global_layout or not self.loaded or self.busy or not self._layout_metadata:
            return
        if not self._business_source_is_ready("保存前不能开始标准化美化。"):
            return
        try:
            parameters = effective_parameters(self._layout_metadata)
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "参数错误", str(error))
            return
        self._leave_editing()
        self._edit_session = None
        task = LayoutTask(self)
        self._optimization = task
        token = self._document_revision
        self.busy = True
        self.layout_progress.setValue(0)
        self.layout_status.setText("正在启动后台处理…")
        task.progress.connect(self.layout_status.setText)
        task.progress.connect(self.message.emit)
        task.progress_percent.connect(self.layout_progress.setValue)
        def receive(result):
            if self._disposed or token != self._document_revision:
                return
            try:
                artifact = Path(result["artifact"]["path"]).resolve()
                if not artifact.is_relative_to(task.directory.resolve()) or not result["validation"]["ok"]:
                    raise ValueError("处理成果位置或状态无效")
                raw = artifact.read_bytes()
                parsed = self._inspect_and_sanitize(raw)
                self._result_bytes, self._result_parsed, self._result_info = raw, parsed, result
                self._result_saved = False
                self.versions.change(raw, "layout")
                self._sync_dirty()
                if self.version_selector.currentIndex() == 1:
                    self._display_version(1)
                else:
                    self.version_selector.setCurrentIndex(1)
                metrics = result["metrics"]
                self.layout_progress.setValue(100)
                self.layout_status.setText(
                    f"处理完成 · 校验通过 · 规范线路 {metrics['normalized_line_widths']} 项 · "
                    f"移动标注 {metrics['moved_text_labels']} 项 · 剩余文字重叠 {metrics['remaining_text_overlaps']} 项。请查看处理说明并导出结果。")
                self.message.emit("标准化美化完成：" + str(artifact))
            except Exception as error:
                self.layout_status.setText("无法接收结果：" + str(error))
        task.succeeded.connect(receive)
        task.failed.connect(lambda message: self.layout_status.setText("处理失败，原图及已有结果保留：" + message))
        def finish():
            if self._optimization is task:
                self._optimization = None
                self.busy = False
                self.state_changed.emit()
            task.deleteLater()
        task.finished.connect(finish)
        self.state_changed.emit()
        task.start(self.path.name, self.svg_bytes, parameters)

    def _cancel_optimization(self):
        if self._optimization:
            self._optimization.cancel()
            self.layout_status.setText("已取消处理，原图及已有结果保留。")

    def _business_source_is_ready(self, message: str) -> bool:
        generated_operations = {"layout", "global_layout"}
        if self.dirty and self.versions.operation not in generated_operations:
            return bool(self._resolve_unsaved(message))
        return True

    def _start_global_layout(self, _checked=False) -> None:
        del _checked
        if self._global_layout or self._optimization or not self.loaded or self.busy:
            return
        if not self._business_source_is_ready("保存前不能开始全局布局优化。"):
            return
        self._leave_editing()
        self._edit_session = None
        task = GlobalLayoutTask(self)
        self._global_layout = task
        token = self._document_revision
        self.busy = True
        self.layout_progress.setValue(0)
        self.global_layout_status.setText("正在启动全局布局后台处理…")
        task.progress.connect(self.global_layout_status.setText)
        task.progress.connect(self.message.emit)
        task.progress_percent.connect(self.layout_progress.setValue)

        def receive(result):
            if self._disposed or token != self._document_revision:
                return
            try:
                artifact = Path(result["artifact"]["path"]).resolve()
                if (
                    not artifact.is_relative_to(task.directory.resolve())
                    or not result["validation"]["ok"]
                ):
                    raise ValueError("全局布局成果位置或状态无效")
                raw = artifact.read_bytes()
                parsed = self._inspect_and_sanitize(raw)
                self._global_result_bytes = raw
                self._global_result_parsed = parsed
                self._global_result_info = result
                self.versions.change(raw, "global_layout")
                self._sync_dirty()
                if self.version_selector.currentIndex() == 2:
                    self._display_version(2)
                else:
                    self.version_selector.setCurrentIndex(2)
                metrics = result["metrics"]
                self.layout_progress.setValue(100)
                self.global_layout_status.setText(
                    "处理完成 · 宏节点布局与站房位置恢复成功 · "
                    f"移动站房 {metrics['moved_stations']} 项 · "
                    f"回写线路链 {metrics['written_chains']} 项。"
                )
                self.message.emit("全局布局优化完成：" + str(artifact))
            except Exception as error:
                self.global_layout_status.setText("无法接收全局布局结果：" + str(error))

        task.succeeded.connect(receive)
        task.failed.connect(
            lambda message: self.global_layout_status.setText(
                "全局布局失败，原图及其他结果保留：" + message
            )
        )

        def finish():
            if self._global_layout is task:
                self._global_layout = None
                self.busy = False
                self.state_changed.emit()
            task.deleteLater()

        task.finished.connect(finish)
        self.state_changed.emit()
        task.start(self.path.name, self.svg_bytes)

    def _cancel_global_layout(self) -> None:
        if self._global_layout:
            self._global_layout.cancel()
            self.global_layout_status.setText("已取消全局布局，原图及已有结果保留。")

    def _display_version(self, index):
        if index == 3 and self.versions.opened:
            parsed = self._inspect_and_sanitize(self.versions.opened)
        elif index == 2:
            parsed = self._global_result_parsed
        elif index == 1:
            parsed = self._result_parsed
        else:
            parsed = self._inspect_and_sanitize(self.versions.working) if self.versions.working else self._source_parsed
        if parsed:
            self._apply_display(parsed)
            self.state_changed.emit()

    def export_result(self, target=None):
        index = self.version_selector.currentIndex()
        if index == 1:
            raw, operation = self._result_bytes, "layout"
        elif index == 2:
            raw, operation = self._global_result_bytes, "global_layout"
        else:
            raw, operation = None, ""
        if raw is None:
            return False
        self.versions.change(raw, operation)
        self._sync_dirty()
        return self._save_svg_dialog(force_as=True, target=target)

    def prepare_close(self):
        return self._prepare_svg_close()

    def _show_layout_report(self):
        if not self._result_info:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("标准化美化处理说明")
        dialog.resize(720, 560)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        labels = {"converted_primitives": "调整线路图元", "normalized_line_widths": "规范线宽",
                  "target_line_width": "目标业务轮廓线宽",
                  "normalized_devices": "规范设备图例", "moved_text_labels": "移动标注",
                  "resolved_text_overlaps": "消除文字重叠", "remaining_text_overlaps": "剩余文字重叠",
                  "skipped_chains": "跳过线路链", "duplicate_text_groups": "重复文字组",
                  "suppressed_duplicate_texts": "抑制重复文字", "normalized_backgrounds": "规范背景",
                  "normalized_electrical_colors": "规范线路颜色", "normalized_station_colors": "规范站房颜色",
                  "normalized_text_colors": "规范文字颜色", "removed_device_black_fills": "清理设备黑色填充"}
        info = self._result_info
        summary = [f"{labels.get(key, key)}：{value}" for key, value in info["metrics"].items()]
        summary += ["", "警告与未解决项：", *(info["validation"]["warnings"] or ["无校验警告"])]
        residual_labels = {"unresolved": "未完成修正", "flying": "疑似飞线", "boundary_exits": "边界出线候选", "unsupported": "不支持的图元"}
        for key, items in info.get("residuals", {}).items():
            summary += ["", f"{residual_labels.get(key, key)}：{len(items)} 项"]
            for item in items:
                summary.append(f"图元 {item['svg_id']} · 业务编号 {', '.join(item['object_ids']) or '无'} · 原因 {item['reason']}")
        names = {item['key']: item['label'] for item in self._layout_metadata['parameters']}
        summary += ["", "本次参数："]
        summary += [f"{names.get(key, key)}：{value}" for key, value in info["parameters"].items()]
        text.setPlainText("\n".join(summary))
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    @classmethod
    def _inspect_and_sanitize(cls, raw: bytes):
        parser = etree.XMLParser(
            recover=False,
            resolve_entities=False,
            no_network=True,
            load_dtd=False,
            remove_comments=False,
            collect_ids=False,
        )
        try:
            root = etree.fromstring(raw, parser=parser)
        except (etree.XMLSyntaxError, ValueError) as exc:
            raise ValueError("SVG XML 解析失败：" + str(exc)) from exc
        if _local_name(root.tag).lower() != "svg":
            raise ValueError("文件根元素不是 SVG。")

        layers: list[str] = []
        labels: dict[str, str] = {}
        details: dict[str, dict[str, Any]] = {}
        index: dict[str, list[str]] = defaultdict(list)

        for element in root.iter():
            if not isinstance(element.tag, str):
                continue
            svg_id = element.get("id", "").strip()
            if svg_id:
                index[svg_id.casefold()].append(svg_id)
                details.setdefault(svg_id, cls._basic_details(element))
            if _local_name(element.tag).lower() != "g" or not svg_id:
                continue
            is_layer = svg_id.lower().endswith("_layer") or any(
                _local_name(key).lower() == "groupmode" and value.lower() == "layer"
                for key, value in element.attrib.items()
            )
            if is_layer and svg_id not in layers:
                layers.append(svg_id)
                label = next(
                    (value for key, value in element.attrib.items() if _local_name(key).lower() == "label"),
                    svg_id,
                )
                labels[svg_id] = label

            metadata = next(
                (
                    child
                    for child in element
                    if isinstance(child.tag, str) and _local_name(child.tag).lower() == "metadata"
                ),
                None,
            )
            if metadata is None:
                continue
            item = cls._metadata_details(element, metadata)
            details[svg_id] = item
            for descendant in metadata.iter():
                node_name = _local_name(descendant.tag).lower() if isinstance(descendant.tag, str) else ""
                if "glink" in node_name:
                    continue
                for key, value in descendant.attrib.items():
                    if _local_name(key).lower() in {"objectid", "objid"} and value:
                        index[value.casefold()].append(svg_id)

        # Adapt both source drawings and generated projections through the public
        # semantic contract. These annotations exist only in the viewing copy.
        from services.svg_objects import describe_objects
        manifest = describe_objects(root)
        elements = {node.get("id"): node for node in root.iter()
                    if isinstance(node.tag, str) and node.get("id")}
        semantic_elements = {}
        for node in root.iter():
            if not isinstance(node.tag, str):
                continue
            for key in ("data-node-key", "data-edge-id", "data-bus-id"):
                if node.get(key):
                    semantic_elements[(key, node.get(key))] = node
            if node.get("data-room-id") and node.getparent() is not None and node.getparent().get("id") == "room-containers":
                semantic_elements[("data-room-id", node.get("data-room-id"))] = node
        generated = any(item["generated"] for item in manifest["objects"].values())
        if generated:
            root.set("data-workbench-generated", "true")
        for layer_id, label in manifest["layers"].items():
            if layer_id in elements:
                elements[layer_id].set("data-workbench-container", "true")
                if _local_name(elements[layer_id].tag) == "g":
                    if layer_id not in layers:
                        layers.append(layer_id)
                    labels[layer_id] = label
        for svg_id, item in manifest["objects"].items():
            element = elements.get(svg_id)
            if element is None and item["properties"].get("dom_id") is None:
                room_id = item["properties"].get("room_id")
                bus_id = item["properties"].get("bus_id")
                candidates = [("data-node-key", item["instance_id"]), ("data-edge-id", item["instance_id"])]
                if bus_id:
                    candidates.append(("data-bus-id", bus_id))
                elif room_id:
                    candidates.append(("data-room-id", room_id))
                element = next((semantic_elements[key] for key in candidates if key in semantic_elements), None)
                if element is not None:
                    element.set("id", svg_id)
                    elements[svg_id] = element
            if element is None:
                continue
            if item["generated"]:
                element.set("data-workbench-object", "true")
                element.set("data-workbench-kind", item["kind"])
                element.set("data-workbench-editable", str(item["editable"]).lower())
                values = details.setdefault(svg_id, cls._basic_details(element))
                kind_label = {"equipment": "设备", "line": "线路", "busbar": "母线", "station": "站房",
                              "feeder": "馈线", "connection": "连接关系"}.get(item["kind"], item["kind"])
                values.update({"对象实例": item["instance_id"], "对象类别": kind_label,
                               "ObjectName": item["name"], "编辑能力": "可编辑" if item["editable"] else "仅查看"})
                if item["business_id"]:
                    values["ObjectID"] = item["business_id"]
                if item["members"]:
                    values["成员对象"] = item["members"]
                if item["edit_reason"]:
                    values["编辑说明"] = item["edit_reason"]
            members = item["members"] if item["generated"] else []
            for value in (item["business_id"], item["name"], item["instance_id"], *members):
                if value:
                    index[str(value).casefold()].append(svg_id)
        for label_id, owner_id in manifest["owners"].items():
            if label_id in elements and owner_id in elements:
                elements[label_id].set("data-workbench-owner", owner_id)
        for matches in index.values():
            matches[:] = [manifest["owners"].get(value, value) for value in matches]

        blocked = cls._sanitize_tree(root)
        display = etree.tostring(root, encoding="unicode", method="xml")
        deduplicated = {key: list(dict.fromkeys(values)) for key, values in index.items()}
        return display, layers, labels, details, deduplicated, blocked

    @staticmethod
    def _basic_details(element) -> dict[str, Any]:
        values: dict[str, Any] = {
            "SVG ID": element.get("id", ""),
            "元素": _local_name(element.tag),
        }
        for key, value in element.attrib.items():
            name = _local_name(key)
            if name != "id":
                values[name] = value
        return values

    @classmethod
    def _metadata_details(cls, group, metadata) -> dict[str, Any]:
        values = cls._basic_details(group)
        collected: dict[str, list[str]] = defaultdict(list)
        for node in metadata.iter():
            if node is metadata or not isinstance(node.tag, str):
                continue
            node_name = _local_name(node.tag)
            for key, value in node.attrib.items():
                label = _local_name(key)
                if node_name.lower() in {"psr_ref", "psrref"} and label.lower() in {
                    "objectid",
                    "objid",
                    "objectname",
                    "psrtype",
                }:
                    display_key = label
                else:
                    display_key = f"{node_name}.{label}"
                if value not in collected[display_key]:
                    collected[display_key].append(value)
        for key, items in collected.items():
            values[key] = items[0] if len(items) == 1 else items
        return values

    @staticmethod
    def _sanitize_tree(root) -> int:
        blocked = 0
        blocked_tags = {"script", "foreignobject", "iframe", "object", "embed", "audio", "video"}
        for element in list(root.iter()):
            if not isinstance(element.tag, str):
                continue
            if _local_name(element.tag).lower() in blocked_tags:
                parent = element.getparent()
                if parent is not None:
                    parent.remove(element)
                    blocked += 1
                continue
            for name, value in list(element.attrib.items()):
                local = _local_name(name).lower()
                lowered = value.strip().lower()
                if local.startswith("on"):
                    del element.attrib[name]
                    blocked += 1
                elif local in {"href", "src"} and value.strip() and not value.strip().startswith("#"):
                    del element.attrib[name]
                    blocked += 1
                elif local == "style":
                    cleaned, count = _sanitize_css(value)
                    if count:
                        element.attrib[name] = cleaned
                        blocked += count
            if _local_name(element.tag).lower() == "style" and element.text:
                cleaned, count = _sanitize_css(element.text)
                if count:
                    element.text = cleaned
                    blocked += count
        return blocked

    def _populate_layers(self) -> None:
        previous = dict(self._layer_states)
        self.layer_list.blockSignals(True)
        self.layer_list.clear()
        self._layer_states = {}
        for layer_id in self.layers:
            visible = previous.get(layer_id, True)
            self._layer_states[layer_id] = visible
            item = QListWidgetItem(self._layer_labels.get(layer_id, layer_id))
            item.setToolTip(layer_id)
            item.setData(Qt.ItemDataRole.UserRole, layer_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
            self.layer_list.addItem(item)
        self.layer_list.blockSignals(False)

    @Slot(QListWidgetItem)
    def _layer_changed(self, item: QListWidgetItem) -> None:
        layer_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        visible = item.checkState() == Qt.CheckState.Checked
        self._layer_states[layer_id] = visible
        self._viewer_call("setLayerVisible", layer_id, visible)

    @Slot(int)
    def _set_zoom_percent(self, percent: int) -> None:
        self.zoom_label.setText(f"{max(0, min(5000, percent))}%")

    @Slot(str)
    def _show_object(self, svg_id: str) -> None:
        self._selected_id = svg_id
        previous = self.object_properties.takeWidget()
        if previous is not None:
            previous.deleteLater()
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        self.object_properties.setWidget(content)
        if not svg_id:
            layout.addWidget(QLabel("点击图中元件，查看对象信息。"))
            layout.addStretch()
            return
        values = self._details_by_id.get(svg_id, {"SVG ID": svg_id})
        names = {"ObjectName": "对象名称", "ObjectID": "业务编号", "SVG ID": "图元编号",
                 "元素": "SVG 元素", "PSRType": "设备类型代码",
                 "PSR_Ref.LineType": "线路类别", "PSR_Ref.TopType": "拓扑类型代码",
                 "PSR_Ref.businessType": "业务类型代码", "Layer_Ref.ObjectName": "所属图层"}
        basic_keys = ["ObjectName", "ObjectID", "对象类别", "对象实例", "编辑能力", "编辑说明",
                      "PSRType", "PSR_Ref.LineType", "Layer_Ref.ObjectName"]
        basic = [(key, values[key]) for key in basic_keys if key in values]
        links = [(key, value) for key, value in values.items() if key.lower().startswith("glink") or key == "成员对象"]
        used = {key for key, _ in basic + links}
        technical = [(key, value) for key, value in values.items() if key not in used]
        for title, rows in [("基本信息", basic), ("关联对象", links), ("技术属性", technical)]:
            if not rows:
                continue
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            for key, value in rows:
                items = value if isinstance(value, list) else [value]
                label = "连接对象编号" if key.lower() == "glink_ref.objectid" else names.get(key, key)
                heading = QLabel(label + (f"（{len(items)} 项）" if isinstance(value, list) else ""))
                heading.setToolTip(key)
                heading.setWordWrap(True)
                group_layout.addWidget(heading)
                for item in items:
                    text = json.dumps(item, ensure_ascii=False) if isinstance(item, (list, dict)) else str(item)
                    row = QHBoxLayout()
                    value_label = QLabel(text or "—")
                    value_label.setObjectName("svgPropertyValue")
                    value_label.setTextFormat(Qt.TextFormat.PlainText)
                    value_label.setWordWrap(True)
                    value_label.setMinimumWidth(0)
                    value_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                    value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                    value_label.setToolTip(text)
                    row.addWidget(value_label, 1)
                    copy = QToolButton()
                    copy.setText("复制")
                    copy.setAutoRaise(True)
                    copy.setToolTip("复制完整值")
                    copy.clicked.connect(lambda _checked=False, value=text: QGuiApplication.clipboard().setText(value))
                    row.addWidget(copy, 0, Qt.AlignmentFlag.AlignTop)
                    group_layout.addLayout(row)
            layout.addWidget(group)
        layout.addStretch()

    def eventFilter(self, watched, event):
        if watched is getattr(self, "layout_status", None) and event.type() == QEvent.Type.ToolTip:
            watched.setToolTip(watched.text())
        return super().eventFilter(watched, event)

    def _set_warning(self) -> None:
        if self._blocked_resources:
            self.warning_label.setText(
                f"为安全离线查看，已从显示副本阻止 {self._blocked_resources} 项脚本或外部资源；原文件未改动。"
            )
            self.warning_label.show()
        else:
            self.warning_label.hide()

    def _update_info(self) -> None:
        mode = "源文件 · 首次保存需另存为" if self.read_only else "工作副本 · 可直接保存"
        if self._edit_mode:
            mode += " · 编辑模式"
        if self.version_selector.currentIndex() == 1:
            mode += " · 美化结果"
        elif self.version_selector.currentIndex() == 2:
            mode += " · 全局布局结果"
        elif self.version_selector.currentIndex() == 3:
            mode += " · 正在预览打开时版本"
        if self.dirty:
            mode += " · 更改未保存"
        status = "已显示" if self.viewer_ready else "正在准备显示"
        self.info.setText(f"{mode}  ｜  {len(self.layers)} 个图层  ｜  {status}")

    def _show_load_error(self, message: str) -> None:
        if "加载失败" in message or "显示失败" in message:
            self._viewer_call("showError", message)

    def supported_actions(self) -> set[str]:
        if not self.loaded or self.busy:
            return set()
        actions = {"copy", "find", "reload", "save", "save_as"}
        if self._edit_mode:
            actions.add("delete")
            if self._edit_session and self._edit_session.can_undo:
                actions.add("undo")
        return actions

    def perform_edit(self, action: str) -> None:
        if action in {"delete", "undo"} and action in self.supported_actions():
            self._canvas_edit_command(action)
            return
        if action != "copy" or action not in self.supported_actions():
            return
        if self._selected_id:
            values = self._details_by_id.get(self._selected_id, {"SVG ID": self._selected_id})
            QGuiApplication.clipboard().setText(
                "\n".join(f"{key}: {value}" for key, value in values.items())
            )
        else:
            self.web_view.page().triggerAction(QWebEnginePage.WebAction.Copy)

    def find_text(self, text: str) -> None:
        query = text.strip()
        if not query:
            return
        matches = list(self._search_index.get(query.casefold(), ()))
        if not matches:
            folded = query.casefold()
            for key, values in self._search_index.items():
                if folded in key:
                    matches.extend(values)
            matches = list(dict.fromkeys(matches))
        if not matches:
            self.message.emit("未找到 SVG ID 或 ObjectID：" + query)
            return
        if len(matches) > 1:
            choices = [f"{i + 1}. {self._details_by_id.get(uid, {}).get('ObjectName', '')} ｜ {uid}"
                       for i, uid in enumerate(matches)]
            choice, ok = QInputDialog.getItem(self, "选择对象实例",
                f"找到 {len(matches)} 个匹配实例，请选择要定位的图元：", choices, 0, False)
            if not ok:
                return
            selected = matches[choices.index(choice)]
        else:
            selected = matches[0]
        self._viewer_call("selectById", selected)

    def save(self, target=None, overwrite_external: bool = False) -> None:
        self._save_working_svg(target, overwrite_external)

    def dispose(self) -> None:
        self._dispose_editing()
        if self._optimization:
            self._optimization.dispose()
        if self._global_layout:
            self._global_layout.dispose()
        if self._metadata_task:
            self._metadata_task.dispose()
        super().dispose()
        self._pending_viewer_calls.clear()
