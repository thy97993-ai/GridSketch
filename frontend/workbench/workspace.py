"""Unified task-two workspace for SVG layout, editing, and diagram generation."""

from __future__ import annotations

from pathlib import Path
from shiboken6 import isValid

from PySide6.QtCore import QSettings, Signal, Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .navigation_catalog import DIAGRAM_TASKS, TOOL_MODULES, WORKSPACE_TITLE, route_title


class Workspace(QWidget):
    """One closeable task surface with a shared SVG document session."""

    state_changed = Signal()
    message = Signal(str)
    route_requested = Signal(str)
    title = WORKSPACE_TITLE
    kind = "功能"
    loaded = True
    handles_managed_save = True
    handles_reload_confirmation = True

    def __init__(
        self,
        settings: QSettings,
        host,
        parent=None,
        *,
        document_factory=None,
        diagram_factory=None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.host = host
        self.current_route = "tools"
        self._disposed = False
        self._document_factory = document_factory
        self._diagram_factory = diagram_factory
        self.svg_document = None
        self.diagram_page = None
        self._focus_restore = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 12, 10, 0)
        outer.setSpacing(8)
        header = QHBoxLayout()
        self.heading = QLabel(WORKSPACE_TITLE)
        self.heading.setObjectName("FunctionPageTitle")
        self.heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.heading.setWordWrap(True)
        header.addWidget(self.heading, 1)
        self.back_button = QPushButton("返回图形工具总览")
        self.back_button.clicked.connect(lambda: self.route_requested.emit("tools"))
        self.back_button.hide()
        header.addWidget(self.back_button)
        outer.addLayout(header)

        self.sections = QStackedWidget(self)
        outer.addWidget(self.sections, 1)
        self.overview_page = self._build_task_overview()
        self.svg_page = self._build_svg_page()
        self.diagram_overview_page = self._build_diagram_overview()
        self.diagram_host = QWidget(self)
        self.diagram_host_layout = QVBoxLayout(self.diagram_host)
        self.diagram_host_layout.setContentsMargins(0, 0, 0, 0)
        for page in (self.overview_page, self.svg_page, self.diagram_overview_page, self.diagram_host):
            self.sections.addWidget(page)

    @property
    def path(self):
        if self.sections.currentWidget() is self.svg_page:
            return getattr(self.svg_document, "path", None)
        return None

    @property
    def external_change_document(self):
        """Expose the actual file document only on its actionable SVG page."""
        return self.svg_document if self.sections.currentWidget() is self.svg_page else None

    @property
    def dirty(self) -> bool:
        return bool(getattr(self.svg_document, "dirty", False))

    @property
    def busy(self) -> bool:
        pages = (self.svg_document, self.diagram_page)
        return any(bool(getattr(page, "busy", False)) for page in pages if page is not None)

    @property
    def read_only(self) -> bool:
        if self.sections.currentWidget() is self.svg_page:
            return bool(getattr(self.svg_document, "read_only", True))
        return True

    def _card(self, title: str, detail: str, route: str) -> QWidget:
        card = QFrame(self)
        card.setObjectName("WelcomeCard")
        layout = QVBoxLayout(card)
        heading = QLabel(title)
        heading.setObjectName("WelcomeCardTitle")
        heading.setWordWrap(True)
        body = QLabel(detail)
        body.setWordWrap(True)
        button = QPushButton("进入")
        button.clicked.connect(lambda _checked=False, value=route: self.route_requested.emit(value))
        layout.addWidget(heading)
        layout.addWidget(body)
        layout.addStretch(1)
        layout.addWidget(button)
        return card

    def _build_task_overview(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        intro = QLabel("图形工具将现有 SVG 标准化、交互式增删设备和模型驱动的四类接线图集中到一个工作台。")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        descriptions = {
            "1": "选择现有 SVG，按当前参数检查并生成标准化美化结果。",
            "2": "在同一 SVG 工作副本中交互式新增、删除和撤销设备。",
            "3": "从用户选择的模型数据生成 单馈线、联络、全站与电源追溯图。",
        }
        for key, title, _code in TOOL_MODULES:
            row.addWidget(self._card(title, descriptions[key], f"tools/{key}"), 1)
        layout.addLayout(row, 1)
        return page

    def _build_svg_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.svg_header = svg_header = QHBoxLayout()
        self.svg_intro = QLabel()
        self.svg_intro.setWordWrap(True)
        svg_header.addWidget(self.svg_intro, 1)
        self.change_svg_button = QPushButton("选择或更换 SVG…")
        self.change_svg_button.setMaximumWidth(140)
        self.change_svg_button.clicked.connect(self._choose_svg)
        svg_header.addWidget(self.change_svg_button)
        self.focus_button = QToolButton(self)
        self.focus_button.setText("专注绘图")
        self.focus_button.setCheckable(True)
        self.focus_button.toggled.connect(self._toggle_focus)
        svg_header.addWidget(self.focus_button)
        self.focus_button.hide()
        layout.addLayout(svg_header)
        self.svg_stack = QStackedWidget(page)

        empty_scroll = QScrollArea(page)
        empty_scroll.setWidgetResizable(True)
        empty_scroll.setFrameShape(QFrame.Shape.NoFrame)
        empty_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        empty = QWidget(empty_scroll)
        empty_layout = QVBoxLayout(empty)
        empty_layout.setContentsMargins(14, 10, 14, 10)
        empty_layout.setSpacing(10)
        self.empty_svg_heading = QLabel()
        self.empty_svg_heading.setObjectName("WelcomeCardTitle")
        self.empty_svg_heading.setWordWrap(True)
        empty_layout.addWidget(self.empty_svg_heading)
        self.empty_svg_label = QLabel()
        self.empty_svg_label.setObjectName("WelcomeSubtitle")
        self.empty_svg_label.setWordWrap(True)
        self.empty_svg_label.setMinimumWidth(0)
        self.empty_svg_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        empty_layout.addWidget(self.empty_svg_label, 0)
        self.empty_choose_button = QPushButton("选择 SVG…")
        self.empty_choose_button.setMaximumWidth(120)
        self.empty_choose_button.clicked.connect(self._choose_svg)
        empty_layout.addWidget(self.empty_choose_button, 0, Qt.AlignmentFlag.AlignLeft)
        empty_layout.addStretch(1)
        empty_scroll.setWidget(empty)
        self.svg_empty_page = empty_scroll
        self.svg_empty_content = empty
        self.svg_document_host = QWidget(page)
        self.svg_document_layout = QVBoxLayout(self.svg_document_host)
        self.svg_document_layout.setContentsMargins(0, 0, 0, 0)
        self.svg_stack.addWidget(empty_scroll)
        self.svg_stack.addWidget(self.svg_document_host)
        layout.addWidget(self.svg_stack, 1)
        self._update_svg_context("tools/1")
        return page

    def _build_diagram_overview(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        intro = QLabel("四类图分别服务于馈线内部结构、馈线间联络、全站汇总和设备电源追溯。选择后进入对应配置页。")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 2, 4, 2)
        content_layout.setSpacing(6)
        descriptions = {
            "single_line": "完整呈现一条馈线从电源到各分支和设备的连接结构，用于查看馈线内部拓扑。",
            "tie_relation": "展示馈线之间的联络对象和连接关系，用于识别跨馈线转供联系。",
            "station_total": "汇总全站各馈线及其联络关系，用于从站级视角查看整体供电结构。",
            "supply_trace": "从指定设备向上追溯供电电源和经过路径，用于说明设备的电源来源。",
        }
        self.diagram_entries = {}
        for diagram_kind, code, title in DIAGRAM_TASKS:
            row = QFrame(content)
            row.setObjectName("DiagramEntry")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 8, 10, 8)
            row_layout.setSpacing(10)
            text_host = QWidget(row)
            text_layout = QVBoxLayout(text_host)
            text_layout.setContentsMargins(0, 0, 0, 0)
            text_layout.setSpacing(2)
            heading = QLabel(f"{code} {title}")
            heading.setObjectName("WelcomeCardTitle")
            heading.setWordWrap(True)
            detail = QLabel(descriptions[diagram_kind])
            detail.setWordWrap(True)
            detail.setMinimumWidth(0)
            detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            text_layout.addWidget(heading)
            text_layout.addWidget(detail)
            row_layout.addWidget(text_host, 1)
            button = QPushButton("进入")
            button.setMaximumWidth(72)
            route = f"tools/3/{diagram_kind}"
            button.clicked.connect(lambda _checked=False, value=route: self.route_requested.emit(value))
            row_layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
            content_layout.addWidget(row)
            self.diagram_entries[diagram_kind] = {
                "row": row,
                "heading": heading,
                "detail": detail,
                "button": button,
                "route": route,
            }
        content_layout.addStretch(1)
        scroll.setWidget(content)
        self.diagram_scroll = scroll
        layout.addWidget(scroll, 1)
        return page

    def _update_svg_context(self, route: str) -> None:
        layout_mode = route == "tools/1"
        if layout_mode:
            self.svg_intro.setText("布局工具 · SVG 标准化美化（处理由用户主动启动）")
            self.empty_svg_heading.setText("选择待标准化的现有 SVG")
            self.empty_svg_label.setText(
                "输入：一份现有 SVG 图纸。\n\n"
                "能做什么：检查图纸并按当前参数生成标准化美化结果；可查看当前、结果和打开时版本。\n\n"
                "操作步骤：选择 SVG → 按需调整参数 → 点击“标准化美化” → 查看并导出结果。打开模块不会自动处理图纸。\n\n"
                "保存规则：源 SVG 保持不变；美化结果单独导出。未保存的工作更改会阻止切换到编辑工具。"
            )
        else:
            self.svg_intro.setText("编辑工具 · 交互式增删设备（先主动开启编辑模式）")
            self.empty_svg_heading.setText("选择需要编辑的现有 SVG")
            self.empty_svg_label.setText(
                "输入：一份可识别图元和连接关系的现有 SVG 图纸。\n\n"
                "能做什么：查看图元属性；开启编辑模式后，可删除所选设备、撤销最近操作，并在线路上设置串入位置后新增设备或站房。\n\n"
                "操作步骤：选择 SVG → 点击“编辑模式” → 选择图元或在线路上设置串入位置 → 执行并检查更改。\n\n"
                "保存规则：更改先保留在内存，源文件受保护时需另存工作副本；未保存的更改会阻止切换到布局工具。"
            )
        has_document = self.svg_document is not None
        self.change_svg_button.setVisible(has_document)
        self.change_svg_button.setText("更换 SVG…")

    def _choose_svg(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "选择 SVG 文件", "", "SVG 文件 (*.svg)")
        if filename:
            self.open_svg(filename)

    def open_svg(self, path: str | Path, mode: str | None = None) -> bool:
        source = Path(path).expanduser()
        if not source.is_file() or source.suffix.lower() != ".svg":
            self.message.emit("请选择可读取的 SVG 文件。")
            return False
        source = source.resolve()
        target_mode = mode or ("edit" if self.current_route == "tools/2" else "layout")
        if target_mode not in {"layout", "edit"}:
            return False
        if self.svg_document is not None:
            try:
                same = Path(self.svg_document.path).resolve() == source
            except (OSError, TypeError):
                same = False
            if same:
                return bool(self.svg_document.set_business_mode(target_mode))
            if not self.svg_document.prepare_close():
                return False
            self._remove_svg_document()
        factory = self._document_factory
        if factory is None:
            from .svg_document import SvgDocument

            factory = SvgDocument
        try:
            document = factory(source, self.svg_document_host, business_mode=target_mode)
        except TypeError:
            document = factory(source, self.svg_document_host)
            if hasattr(document, "set_business_mode") and not document.set_business_mode(target_mode):
                document.deleteLater()
                return False
        self.svg_document = document
        toolbar = getattr(document, "primary_toolbar", None)
        if toolbar is not None:
            for button in (self.change_svg_button, self.focus_button):
                self.svg_header.removeWidget(button)
                toolbar.insertWidget(toolbar.count() - 1, button, 0, Qt.AlignmentFlag.AlignTop)
        self.svg_document_layout.addWidget(document)
        document.state_changed.connect(self.state_changed.emit)
        document.message.connect(self.message.emit)
        route_signal = getattr(document, "business_route_requested", None)
        if route_signal is not None:
            route_signal.connect(self._request_svg_business)
        self.svg_stack.setCurrentWidget(self.svg_document_host)
        self.change_svg_button.show()
        self.focus_button.show()
        self._sync_svg_chrome()
        self.state_changed.emit()
        return True

    def _request_svg_business(self, mode: str) -> None:
        target = {"layout": "tools/1", "edit": "tools/2"}.get(mode)
        if target and self.navigate(target):
            self.route_requested.emit(target)

    def _remove_svg_document(self) -> None:
        self.focus_button.setChecked(False)
        for button in (self.change_svg_button, self.focus_button):
            button.setParent(self.svg_page)
            self.svg_header.addWidget(button)
        document, self.svg_document = self.svg_document, None
        if document is not None:
            self.svg_document_layout.removeWidget(document)
            document.dispose()
            document.deleteLater()
        self.svg_stack.setCurrentWidget(self.svg_empty_page)
        self.change_svg_button.hide()
        self.focus_button.hide()

    def _sync_svg_chrome(self) -> None:
        editing = self.current_route in {"tools/1", "tools/2"} and self.svg_document is not None
        self.heading.setVisible(not editing)
        self.back_button.setVisible(self.current_route != "tools" and not editing)
        self.svg_intro.setVisible(self.svg_document is None)

    def _toggle_focus(self, enabled: bool) -> None:
        self.focus_button.setText("退出专注" if enabled else "专注绘图")
        if enabled:
            states = []
            for name in ("task_navigation_action", "file_browser_action"):
                action = getattr(self.host, name, None)
                if action is not None:
                    states.append((action, action.isChecked()))
                    if action.isChecked():
                        action.trigger()
            document = self.svg_document
            panels = []
            for name in ("layers_button", "properties_button"):
                button = getattr(document, name, None)
                if button is not None:
                    panels.append((button, button.isChecked()))
                    button.setChecked(False)
            self._focus_restore = (states, panels)
        elif self._focus_restore is not None:
            states, panels = self._focus_restore
            self._focus_restore = None
            for action, checked in states:
                if isValid(action) and action.isChecked() != checked:
                    action.trigger()
            for button, checked in panels:
                if isValid(button):
                    button.setChecked(checked)

    def hideEvent(self, event) -> None:
        self.focus_button.setChecked(False)
        super().hideEvent(event)

    def _ensure_diagram_page(self):
        if self.diagram_page is not None:
            return self.diagram_page
        factory = self._diagram_factory
        if factory is None:
            from .diagram_page import DiagramGenerationPage

            factory = DiagramGenerationPage
        self.diagram_page = factory(self.settings, self.host, self.diagram_host)
        self.diagram_host_layout.addWidget(self.diagram_page)
        self.diagram_page.state_changed.connect(self.state_changed.emit)
        self.diagram_page.message.connect(self.message.emit)
        return self.diagram_page

    def navigate(self, route: str) -> bool:
        valid = {"tools", "tools/1", "tools/2", "tools/3"}
        valid.update(f"tools/3/{kind}" for kind, _code, _title in DIAGRAM_TASKS)
        if route not in valid:
            return False
        if route in {"tools/1", "tools/2"} and self.svg_document is not None:
            mode = "layout" if route.endswith("/1") else "edit"
            if not self.svg_document.set_business_mode(mode):
                return False
        if route.startswith("tools/3/"):
            page = self._ensure_diagram_page()
            if not page.set_route_kind(route.rsplit("/", 1)[-1]):
                return False
            target = self.diagram_host
        elif route == "tools/3":
            target = self.diagram_overview_page
        elif route in {"tools/1", "tools/2"}:
            target = self.svg_page
            self._update_svg_context(route)
        else:
            target = self.overview_page
        self.current_route = route
        if target is not self.svg_page:
            self.focus_button.setChecked(False)
        self.heading.setText(route_title(route))
        self._sync_svg_chrome()
        self.sections.setCurrentWidget(target)
        self.state_changed.emit()
        return True

    def refresh_datasets(self) -> None:
        if self.diagram_page is not None:
            self.diagram_page.refresh_datasets()

    def supported_actions(self) -> set[str]:
        if self.sections.currentWidget() is self.svg_page and self.svg_document is not None:
            supported = self.svg_document.supported_actions()
            return set(supported) & {"copy", "find", "reload", "save", "save_as", "delete", "undo"}
        return set()

    def perform_edit(self, action: str) -> None:
        if self.svg_document is not None:
            self.svg_document.perform_edit(action)

    def find_text(self, text: str) -> None:
        if self.svg_document is not None:
            self.svg_document.find_text(text)

    def reload(self, encoding=None) -> bool:
        if self.sections.currentWidget() is not self.svg_page or self.svg_document is None:
            return False
        return self.svg_document.reload(encoding)

    def save_managed(self) -> bool:
        if self.svg_document is None or self.busy:
            return False
        return bool(self.svg_document._save_svg_dialog(force_as=self.svg_document.read_only))

    def save_managed_as(self) -> bool:
        if self.svg_document is None or self.busy:
            return False
        return bool(self.svg_document._save_svg_dialog(force_as=True))

    def prepare_close(self) -> bool:
        if self.svg_document is not None and not self.svg_document.prepare_close():
            return False
        if self.diagram_page is not None and not self.diagram_page.prepare_close():
            return False
        return True

    def can_close(self) -> bool:
        return self.prepare_close()

    def set_theme(self, theme: str) -> None:
        for page in (self.svg_document, self.diagram_page):
            if page is not None and hasattr(page, "set_theme"):
                page.set_theme(theme)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        narrow = event.size().width() < 600
        self.heading.setStyleSheet(f"font-size: {18 if narrow else 20}px; font-weight: 600;")
        self.back_button.setText("返回总览" if narrow else "返回图形工具总览")
        super().resizeEvent(event)

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.focus_button.setChecked(False)
        if self.svg_document is not None:
            self.svg_document.dispose()
        if self.diagram_page is not None:
            self.diagram_page.dispose()
