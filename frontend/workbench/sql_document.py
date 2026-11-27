"""SQL source editor with read-only static structure and INSERT previews."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QModelIndex, QRegularExpression, QThreadPool, QTimer, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QKeySequence,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .documents import TextDocument
from .files import decode_text
from .jobs import Job
from .style import current_theme
from .sql_preview import (
    SqlFilterProxyModel,
    SqlPreview,
    SqlTableModel,
    parse_sql_text,
)


LARGE_SOURCE_BYTES = 4 * 1024 * 1024
SOURCE_DISPLAY_CHARS = 4 * 1024 * 1024


class _SqlHighlighter(QSyntaxHighlighter):
    """Small visual highlighter; parsing remains independent of highlighting."""

    def __init__(self, document):
        super().__init__(document)
        self.set_theme(current_theme())

    def set_theme(self, theme):
        dark = theme == "dark"
        keyword_format = QTextCharFormat()
        keyword_format.setForeground(QColor("#8db9ff" if dark else "#315ca8"))
        keyword_format.setFontWeight(QFont.Weight.Bold)
        keywords = (
            "CREATE|SCHEMA|TABLE|COMMENT|ON|COLUMN|IS|INSERT|INTO|VALUES|"
            "UPDATE|SET|DELETE|FROM|WHERE|AND|OR|NULL|NOT|PRIMARY|KEY|"
            "CONSTRAINT|SELECT|AS|JOIN|ORDER|BY|GROUP|ALTER|DROP"
        )
        self._rules: list[tuple[QRegularExpression, QTextCharFormat]] = [
            (QRegularExpression(rf"\b(?:{keywords})\b", QRegularExpression.PatternOption.CaseInsensitiveOption), keyword_format)
        ]

        string_format = QTextCharFormat()
        string_format.setForeground(QColor("#efbf89" if dark else "#8b4b19"))
        self._rules.append((QRegularExpression(r"'(?:''|[^'])*'"), string_format))

        comment_format = QTextCharFormat()
        comment_format.setForeground(QColor("#9ab9a2" if dark else "#6d7b6d"))
        self._rules.append((QRegularExpression(r"--[^\n]*"), comment_format))
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API
        for pattern, text_format in self._rules:
            matches = pattern.globalMatch(text)
            while matches.hasNext():
                match = matches.next()
                self.setFormat(match.capturedStart(), match.capturedLength(), text_format)


class _SqlDataView(QTableView):
    def copy_selection(self) -> None:
        indexes = self.selectedIndexes()
        if not indexes:
            return
        rows = sorted({index.row() for index in indexes})
        columns = sorted({index.column() for index in indexes})
        selected = {(index.row(), index.column()): index for index in indexes}
        lines: list[str] = []
        for row in rows:
            values: list[str] = []
            for column in columns:
                index = selected.get((row, column))
                value = "" if index is None else index.data(Qt.ItemDataRole.DisplayRole)
                values.append("" if value is None else str(value))
            lines.append("\t".join(values))
        QGuiApplication.clipboard().setText("\n".join(lines))

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return
        super().keyPressEvent(event)


class SqlDocument(TextDocument):
    """Editable SQL text plus static, never-executed metadata/data views."""

    def set_theme(self, theme):
        self._highlighter.set_theme(theme)

    kind = "SQL"

    def __init__(self, path=None, parent=None):
        super().__init__(Path(path) if path else None, parent)
        self.preview = SqlPreview(source_path=str(self.path) if self.path else None)
        self.preview_busy = False
        self.preview_stale = False
        self.large_mode = False
        self._large_full_text = ""
        self._full_line_count = 1
        self._displayed_line_count = 1
        self._loading_source = False
        self._edit_revision = 0
        self._preview_generation = 0
        self._preview_job: Job | None = None

        self.layout.removeWidget(self.editor)
        self._build_ui()
        self._highlighter = _SqlHighlighter(self.editor.document())
        self.editor.cursorPositionChanged.connect(self._update_cursor_position)
        self.editor.textChanged.connect(self._source_changed)
        self.state_changed.connect(self._sync_editor_read_only)
        self._update_cursor_position()
        self.update_info()
        if not self.path:
            self.preview_busy = True
            self.refresh_button.setText("取消预览")
            self.preview_state.setText("正在按当前源码缓冲生成静态预览…")
            QTimer.singleShot(0, self.refresh_preview)

    def _build_ui(self) -> None:
        preview_bar = QHBoxLayout()
        self.refresh_button = QPushButton("刷新结构与数据预览")
        self.refresh_button.clicked.connect(self._refresh_or_cancel)
        self.preview_state = QLabel("预览尚未生成")
        self.preview_state.setWordWrap(True)
        preview_bar.addWidget(self.refresh_button)
        preview_bar.addWidget(self.preview_state, 1)
        self.layout.addLayout(preview_bar)

        self.preview_tabs = QTabWidget()
        self.preview_tabs.setObjectName("sqlPreviewTabs")

        source_page = QWidget()
        source_layout = QVBoxLayout(source_page)
        source_layout.setContentsMargins(0, 4, 0, 0)
        self.source_notice = QLabel()
        self.source_notice.setWordWrap(True)
        self.source_notice.setObjectName("DocumentNotice")
        self.source_notice.hide()
        source_layout.addWidget(self.source_notice)
        source_layout.addWidget(self.editor, 1)
        self.cursor_position = QLabel("第 1 行，第 1 列")
        self.cursor_position.setAlignment(Qt.AlignmentFlag.AlignRight)
        source_layout.addWidget(self.cursor_position)
        self.preview_tabs.addTab(source_page, "源码")

        structure_page = QWidget()
        structure_layout = QVBoxLayout(structure_page)
        structure_layout.setContentsMargins(0, 4, 0, 0)
        self.structure_summary = QLabel("静态结构预览，不连接数据库。")
        self.structure_summary.setWordWrap(True)
        structure_layout.addWidget(self.structure_summary)
        self.structure_view = QTreeWidget()
        self.structure_view.setObjectName("sqlStructureView")
        self.structure_view.setHeaderLabels(["表 / 字段", "类型", "注释", "静态记录", "源码行"])
        self.structure_view.setAlternatingRowColors(True)
        self.structure_view.itemDoubleClicked.connect(self._jump_from_structure)
        structure_layout.addWidget(self.structure_view, 1)
        self.preview_tabs.addTab(structure_page, "表结构")

        data_page = QWidget()
        data_layout = QVBoxLayout(data_page)
        data_layout.setContentsMargins(0, 4, 0, 0)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("表"))
        self.table_selector = QComboBox()
        self.table_selector.setMinimumWidth(260)
        self.table_selector.currentIndexChanged.connect(self._select_table)
        controls.addWidget(self.table_selector)
        controls.addWidget(QLabel("筛选"))
        self.data_filter = QLineEdit()
        self.data_filter.setPlaceholderText("输入设备 ID 或任意单元格文本；仅筛选当前视图")
        self.data_filter.setClearButtonEnabled(True)
        controls.addWidget(self.data_filter, 1)
        self.jump_button = QPushButton("跳到源码行")
        self.jump_button.clicked.connect(self._jump_to_source)
        controls.addWidget(self.jump_button)
        data_layout.addLayout(controls)

        self.data_summary = QLabel("数据来自脚本中的静态 INSERT，不是 SQL 执行结果。")
        self.data_summary.setWordWrap(True)
        data_layout.addWidget(self.data_summary)

        self.table_model = SqlTableModel(self)
        self.table_proxy = SqlFilterProxyModel(self)
        self.table_proxy.setSourceModel(self.table_model)
        self.data_filter.textChanged.connect(self._filter_data)

        self.table_view = _SqlDataView()
        self.table_view.setObjectName("sqlDataView")
        self.table_view.setModel(self.table_proxy)
        self.table_view.setSortingEnabled(True)
        self.table_proxy.sort(-1)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_view.doubleClicked.connect(self._jump_to_source)
        self.table_view.selectionModel().currentChanged.connect(self._show_cell_detail)

        self.cell_detail = QPlainTextEdit()
        self.cell_detail.setReadOnly(True)
        self.cell_detail.setMaximumHeight(110)
        self.cell_detail.setPlaceholderText("选择单元格可查看完整文本；SQL NULL 与空字符串分别显示。")

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.table_view)
        splitter.addWidget(self.cell_detail)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        data_layout.addWidget(splitter, 1)
        self.preview_tabs.addTab(data_page, "数据预览")
        self.layout.addWidget(self.preview_tabs, 1)

    def _sync_editor_read_only(self) -> None:
        self.editor.setReadOnly(
            self.read_only or self.large_mode or self.busy or not self.loaded
        )

    def update_info(self) -> None:
        encoding = getattr(self, "encoding", "utf-8").upper()
        if getattr(self, "large_mode", False):
            size = len(getattr(self, "original_bytes", b""))
            shown = getattr(self, "_displayed_line_count", 0)
            total = getattr(self, "_full_line_count", 0)
            self.info.setText(
                f"大文件只读源码摘录  ｜  {encoding}  ｜  完整 {size:,} 字节、"
                f"{total:,} 行  ｜  当前显示前 {shown:,} 行  ｜  另存保留完整原始字节"
            )
            return
        mode = "原始数据 · 只读，另存后可编辑" if self.read_only else "工作文件 · 可编辑"
        self.info.setText(f"{mode}  ｜  {encoding}  ｜  离线 SQL 脚本")

    def reload(self, encoding=None):
        if not self.path:
            return
        self.cancel_preview(silent=True)
        path = self.path

        def read(job):
            raw = path.read_bytes()
            job.check()
            decoded = decode_text(raw, encoding)
            full_text = decoded.text
            full_lines = full_text.count("\n") + 1
            large = len(raw) > LARGE_SOURCE_BYTES
            display_text = full_text
            if large and len(display_text) > SOURCE_DISPLAY_CHARS:
                cut = display_text.rfind("\n", 0, SOURCE_DISPLAY_CHARS)
                display_text = display_text[: cut if cut > 0 else SOURCE_DISPLAY_CHARS]
            job.check()
            return decoded, raw, full_text, display_text, full_lines, large

        def receive(result):
            decoded, raw, full_text, display_text, full_lines, large = result
            self._loading_source = True
            try:
                self.original_bytes = raw
                self.encoding, self.newline = decoded.encoding, decoded.newline
                self.large_mode = large
                self._large_full_text = full_text if large else ""
                self._full_line_count = full_lines
                self._displayed_line_count = display_text.count("\n") + 1
                self.editor.setPlainText(display_text)
                self.editor.document().setModified(False)
                self._edit_revision += 1
            finally:
                self._loading_source = False
            if large:
                self.source_notice.setText(
                    f"为保持界面流畅，源码区只显示完整文件前 {self._displayed_line_count:,} 行；"
                    f"结构与数据预览仍扫描完整 {self._full_line_count:,} 行。此模式不在摘录中编辑，"
                    "“另存为”写出完整原始字节，不会保存截断内容。"
                )
                self.source_notice.show()
            else:
                self.source_notice.hide()
            self._sync_editor_read_only()
            self.update_info()
            # Keep the public busy flag true across the one-event handoff from
            # file loading to preview parsing, so callers cannot observe a
            # false "fully ready" state between the two jobs.
            self.preview_busy = True
            self.refresh_button.setText("取消预览")
            self.preview_state.setText("正在按当前源码缓冲生成静态预览…")
            QTimer.singleShot(0, self.refresh_preview)

        self.start_load(read, receive)

    def save(self, target=None, overwrite_external=False):
        if not self.large_mode:
            return super().save(target, overwrite_external)
        if target and Path(target).suffix.lower() != ".sql":
            raise ValueError("SQL 脚本请保存为 .sql 文件。")
        if self.dirty:
            raise ValueError("大文件摘录不能作为保存源；请重新加载后另存完整原始文件。")
        self.save_bytes(self.original_bytes, target, overwrite_external)
        self.editor.document().setModified(False)
        self._sync_editor_read_only()
        self.update_info()

    def _source_changed(self) -> None:
        if self._loading_source:
            return
        self._edit_revision += 1
        self.preview_stale = True
        if self._preview_job is not None:
            self._preview_job.cancelled.set()
            self._preview_generation += 1
            self._preview_job = None
            self.preview_busy = False
        self.preview_state.setText("源码已修改；结构与数据预览已过期，请显式刷新。")
        self.refresh_button.setText("刷新结构与数据预览")
        self.state_changed.emit()

    def _source_text_for_preview(self) -> str:
        return self._large_full_text if self.large_mode else self.editor.toPlainText()

    def _refresh_or_cancel(self) -> None:
        if self.preview_busy:
            self.cancel_preview()
        else:
            self.refresh_preview()

    def refresh_preview(self) -> None:
        if self._disposed or not self.loaded or self.busy:
            return
        self.cancel_preview(silent=True)
        self._preview_generation += 1
        generation = self._preview_generation
        revision = self._edit_revision
        text = self._source_text_for_preview()
        source_path = str(self.path) if self.path else None
        self.preview_busy = True
        self.preview_stale = False
        self.refresh_button.setText("取消预览")
        self.preview_state.setText("正在按当前源码缓冲生成静态预览…")
        self.state_changed.emit()

        def parse(job):
            return parse_sql_text(
                text,
                source_path,
                cancel=job.cancelled,
                progress=lambda current, total: job.signals.progress.emit(
                    f"正在解析 SQL：{current:,} / {total:,} 个字符"
                ),
            )

        job = Job(parse)
        self._preview_job = job

        def valid() -> bool:
            return not self._disposed and generation == self._preview_generation

        def receive(result) -> None:
            if not valid():
                return
            if revision != self._edit_revision:
                self.preview_stale = True
                self.preview_state.setText("源码已修改；刚完成的预览已丢弃，请重新刷新。")
                return
            self.preview = result
            self.preview_stale = False
            self._render_preview()

        def failed(error: str) -> None:
            if valid():
                self.preview_state.setText("预览失败：" + error)
                self.message.emit("SQL 静态预览失败：" + error)

        def progress(message: str) -> None:
            if valid():
                self.preview_state.setText(message)

        def finished() -> None:
            if not valid():
                return
            self._preview_job = None
            self.preview_busy = False
            self.refresh_button.setText("刷新结构与数据预览")
            self.state_changed.emit()

        job.signals.result.connect(receive)
        job.signals.failed.connect(failed)
        job.signals.progress.connect(progress)
        job.signals.finished.connect(finished)
        QThreadPool.globalInstance().start(job)

    def cancel_preview(self, silent=False) -> None:
        if self._preview_job is not None:
            self._preview_job.cancelled.set()
            self._preview_job = None
        was_busy = self.preview_busy
        self._preview_generation += 1
        self.preview_busy = False
        self.refresh_button.setText("刷新结构与数据预览")
        if was_busy and not silent:
            self.preview_stale = True
            self.preview_state.setText("静态预览已取消；源码未改变。")
            self.state_changed.emit()

    def _render_preview(self) -> None:
        preview = self.preview
        self.structure_view.clear()
        for key, table in preview.tables.items():
            table_item = QTreeWidgetItem(
                [
                    key,
                    "表",
                    table.comment or "",
                    f"{table.total_rows:,}",
                    str(table.start_line or ""),
                ]
            )
            table_item.setData(0, Qt.ItemDataRole.UserRole, table.start_line or 0)
            self.structure_view.addTopLevelItem(table_item)
            for column in table.columns:
                nullable = table.column_nullable.get(column)
                nullable_text = "" if nullable is None else ("可空" if nullable else "非空")
                column_item = QTreeWidgetItem(
                    [
                        column,
                        table.column_types.get(column, "未提供")
                        + (f" · {nullable_text}" if nullable_text else ""),
                        table.column_comments.get(column, ""),
                        "",
                        str(table.start_line or ""),
                    ]
                )
                column_item.setData(0, Qt.ItemDataRole.UserRole, table.start_line or 0)
                table_item.addChild(column_item)
        self.structure_view.resizeColumnToContents(0)
        self.structure_view.resizeColumnToContents(1)

        selected_key = self.table_selector.currentData()
        self.table_selector.blockSignals(True)
        self.table_selector.clear()
        for key, table in preview.tables.items():
            self.table_selector.addItem(f"{key}  ({table.total_rows:,})", key)
        if selected_key:
            selected_index = self.table_selector.findData(selected_key)
            if selected_index >= 0:
                self.table_selector.setCurrentIndex(selected_index)
        self.table_selector.blockSignals(False)
        self._select_table(self.table_selector.currentIndex())

        warning_text = "  ".join(preview.warnings[:3])
        if len(preview.warnings) > 3:
            warning_text += f"  另有 {len(preview.warnings) - 3} 条提示。"
        self.structure_summary.setText(
            f"静态结构：{len(preview.tables):,} 个表；完整脚本 {preview.statement_count:,} 条语句，"
            f"{preview.unsupported_count:,} 条仅支持源码查看。"
            + (f"  {warning_text}" if warning_text else "")
        )
        self.preview_state.setText(
            f"预览已更新：{len(preview.tables):,} 个表、{preview.total_rows:,} 条静态 INSERT 记录"
            + (
                f"（显示缓存 {preview.cached_rows:,} 条）"
                if preview.cache_truncated
                else ""
            )
            + "。不连接或执行数据库。"
        )

    def _select_table(self, index: int) -> None:
        key = self.table_selector.itemData(index) if index >= 0 else None
        table = self.preview.tables.get(key) if key else None
        self.table_model.set_table(table)
        # A newly selected table starts in source-file order. Sorting begins
        # only after the user explicitly clicks a column header.
        self.table_proxy.sort(-1)
        self.table_proxy.invalidate()
        self.cell_detail.clear()
        if table is None:
            self.data_summary.setText("数据来自脚本中的静态 INSERT，不是 SQL 执行结果。")
            return
        header_metrics = self.table_view.horizontalHeader().fontMetrics()
        for column_index, column_name in enumerate(table.columns):
            header_width = header_metrics.horizontalAdvance(column_name) + 40
            self.table_view.setColumnWidth(column_index, max(120, min(header_width, 260)))
        self.data_summary.setText(
            f"{key}：完整脚本中 {table.total_rows:,} 条记录，当前可查看 {len(table.rows):,} 条。"
            "NULL 显示为“NULL”，空字符串显示为空白；筛选和排序只影响当前视图。"
        )

    def _filter_data(self, text: str) -> None:
        self.table_proxy.set_query(text)
        key = self.table_selector.currentData()
        table = self.preview.tables.get(key) if key else None
        if table is not None:
            self.data_summary.setText(
                f"{key}：当前筛选显示 {self.table_proxy.rowCount():,} / {len(table.rows):,} 条缓存记录；"
                f"完整脚本共 {table.total_rows:,} 条。筛选和排序不改动源码或预览数据。"
            )

    def _source_row(self, proxy_index: QModelIndex | None = None):
        index = proxy_index if proxy_index is not None and proxy_index.isValid() else self.table_view.currentIndex()
        if not index.isValid():
            return None, None
        source_index = self.table_proxy.mapToSource(index)
        return self.table_model.row_at(source_index.row()), source_index

    def _show_cell_detail(self, current: QModelIndex, _previous: QModelIndex) -> None:
        row, source_index = self._source_row(current)
        if row is None or source_index is None or self.table_model.table is None:
            self.cell_detail.clear()
            return
        column = self.table_model.table.columns[source_index.column()]
        value = row.values[source_index.column()]
        display = "SQL NULL" if value is None else "空字符串（''）" if value == "" else value
        self.cell_detail.setPlainText(
            f"字段：{column}\n源码：第 {row.start_line}–{row.end_line} 行，语句 {row.statement_index}\n值：{display}"
        )

    def _jump_to_source(self, index: QModelIndex | None = None) -> None:
        row, _ = self._source_row(index if isinstance(index, QModelIndex) else None)
        if row is None:
            self.message.emit("请先选择一条静态 INSERT 记录。")
            return
        self._jump_to_line(row.start_line)

    def _jump_from_structure(self, item: QTreeWidgetItem, _column: int) -> None:
        line = int(item.data(0, Qt.ItemDataRole.UserRole) or 0)
        if line:
            self._jump_to_line(line)

    def _jump_to_line(self, line: int) -> None:
        if self.large_mode and line > self._displayed_line_count:
            self.message.emit(
                f"目标在完整文件第 {line:,} 行，超出当前源码摘录前 {self._displayed_line_count:,} 行；"
                "数据详情仍保留该完整文件行号。"
            )
            return
        block = self.editor.document().findBlockByNumber(max(line - 1, 0))
        if not block.isValid():
            self.message.emit(f"源码中没有第 {line:,} 行。")
            return
        cursor = QTextCursor(block)
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()
        self.preview_tabs.setCurrentIndex(0)
        self.editor.setFocus()

    def _update_cursor_position(self) -> None:
        cursor = self.editor.textCursor()
        self.cursor_position.setText(
            f"第 {cursor.blockNumber() + 1:,} 行，第 {cursor.positionInBlock() + 1:,} 列"
        )

    def supported_actions(self):
        values = super().supported_actions()
        if self.large_mode and self.loaded and not self.busy:
            values.discard("save")
            values.discard("cut")
            values.discard("paste")
            values.discard("replace")
        return values

    def perform_edit(self, action):
        if self.preview_tabs.currentIndex() == 2 and action in {"copy", "select_all"}:
            if action == "copy":
                self.table_view.copy_selection()
            else:
                self.table_view.selectAll()
            return
        super().perform_edit(action)

    def find_text(self, text):
        self.preview_tabs.setCurrentIndex(0)
        super().find_text(text)

    def replace_text(self, old, new, replace_all=False):
        self.preview_tabs.setCurrentIndex(0)
        return super().replace_text(old, new, replace_all)

    def dispose(self):
        self.cancel_preview(silent=True)
        super().dispose()
