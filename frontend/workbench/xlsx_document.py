"""Safe, limited XLSX viewing and work-copy editing for the workbench.

This module deliberately does not expose workbook-structure or business-result
operations.  It edits only basic cell values in a user-created work copy.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from io import BytesIO
from numbers import Real
from pathlib import Path
import math
import re
import warnings
from zipfile import BadZipFile, ZipFile

from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell, ILLEGAL_CHARACTERS_RE
from openpyxl.utils import get_column_letter
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableView,
)

from .documents import BaseDocument
from .files import is_protected
from .style import current_theme, THEMES


_INTEGER_RE = re.compile(r"^[+-]?\d+$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?$|^[+-]?\d+[eE][+-]?\d+$")

# Package parts that openpyxl cannot reliably round-trip.  Such workbooks can
# still be inspected and copied byte-for-byte, but are never rewritten here.
_UNSUPPORTED_PART_PREFIXES = (
    "customxml/",
    "customui/",
    "xl/activex/",
    "xl/charts/",
    "xl/ctrlprops/",
    "xl/diagrams/",
    "xl/drawings/",
    "xl/embeddings/",
    "xl/externallinks/",
    "xl/media/",
    "xl/model/",
    "xl/pivotcache/",
    "xl/pivottables/",
    "xl/slicers/",
    "xl/webextensions/",
)
_UNSUPPORTED_PARTS = {
    "xl/connections.xml",
    "xl/vbaproject.bin",
    "xl/xmlmaps.xml",
}


def _display_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def _xlsx_rgb(color) -> QColor | None:
    if color is None or getattr(color, "type", None) != "rgb":
        return None
    rgb = getattr(color, "rgb", None)
    if not isinstance(rgb, str):
        return None
    rgb = rgb[-6:]
    result = QColor("#" + rgb)
    return result if result.isValid() else None


def _unsupported_package_parts(raw: bytes) -> list[str]:
    try:
        with ZipFile(BytesIO(raw)) as archive:
            names = [name.replace("\\", "/").lower() for name in archive.namelist()]
    except BadZipFile as exc:
        raise ValueError("文件不是有效的 XLSX 工作簿。") from exc
    matches = {
        name
        for name in names
        if name in _UNSUPPORTED_PARTS or any(name.startswith(prefix) for prefix in _UNSUPPORTED_PART_PREFIXES)
    }
    return sorted(matches)


@dataclass
class _LoadedWorkbook:
    raw: bytes
    workbook: object
    cached_workbook: object
    unsupported_parts: list[str]
    load_warnings: list[str]


class _CellEditCommand(QUndoCommand):
    def __init__(
        self,
        model: "XlsxTableModel",
        sheet_name: str,
        row: int,
        column: int,
        old_value,
        old_data_type: str,
        new_value,
        new_data_type: str,
    ) -> None:
        super().__init__(f"编辑 {get_column_letter(column + 1)}{row + 1}")
        self.model = model
        self.sheet_name = sheet_name
        self.row = row
        self.column = column
        self.old_value = old_value
        self.old_data_type = old_data_type
        self.new_value = new_value
        self.new_data_type = new_data_type

    def redo(self) -> None:
        self.model._apply_value(
            self.sheet_name, self.row, self.column, self.new_value, self.new_data_type
        )

    def undo(self) -> None:
        self.model._apply_value(
            self.sheet_name, self.row, self.column, self.old_value, self.old_data_type
        )


class XlsxTableModel(QAbstractTableModel):
    """Virtual table model backed directly by the current openpyxl worksheet."""

    def __init__(self, document: "XlsxDocument") -> None:
        super().__init__(document)
        self.document = document
        self.worksheet = None
        self.cached_worksheet = None
        self._row_count = 0
        self._column_count = 0
        self._row_search_cache: dict[int, str] = {}

    def set_sheet(self, worksheet, cached_worksheet=None) -> None:
        self.beginResetModel()
        self.worksheet = worksheet
        self.cached_worksheet = cached_worksheet
        # openpyxl computes these dimensions by traversing the cell dictionary.
        # Qt asks repeatedly while filtering/painting; sheet structure is fixed.
        self._row_count = int(worksheet.max_row or 1) if worksheet is not None else 0
        self._column_count = int(worksheet.max_column or 1) if worksheet is not None else 0
        self._row_search_cache.clear()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt API
        if parent.isValid() or self.worksheet is None:
            return 0
        return self._row_count

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802 - Qt API
        if parent.isValid() or self.worksheet is None:
            return 0
        return self._column_count

    def _existing_cell(self, row: int, column: int):
        if self.worksheet is None:
            return None
        return self.worksheet._cells.get((row + 1, column + 1))

    def cached_value(self, row: int, column: int):
        if self.cached_worksheet is None:
            return None
        cached = self.cached_worksheet._cells.get((row + 1, column + 1))
        return None if cached is None else cached.value

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        cell = self._existing_cell(index.row(), index.column())
        value = None if cell is None else cell.value
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return _display_value(value)
        if role == Qt.ItemDataRole.ToolTipRole and value is not None:
            return self.document.cell_detail(index.row(), index.column())
        if cell is not None and not isinstance(cell, MergedCell):
            if role == Qt.ItemDataRole.BackgroundRole and cell.fill.fill_type == "solid":
                background = _xlsx_rgb(cell.fill.fgColor)
                if background is not None:
                    return QBrush(background)
            if role == Qt.ItemDataRole.ForegroundRole:
                foreground = _xlsx_rgb(cell.font.color)
                background = _xlsx_rgb(cell.fill.fgColor) if cell.fill.fill_type == "solid" else None
                if background is None and foreground is not None and current_theme() == "dark":
                    if foreground.saturation() < 30:
                        return QBrush(QColor(THEMES["dark"]["text"]))
                    if foreground.lightness() < 110:
                        return QBrush(foreground.lighter(180))
                if background is not None and foreground is None:
                    return QBrush(QColor("#202124" if background.lightness() > 128 else "#f1f5f9"))
                if foreground is not None:
                    # Excel files sometimes specify white font without a
                    # retained solid fill. Keep table text legible in that case.
                    if foreground.lightness() > 220 and (background is None or background.lightness() > 220):
                        return QBrush(QColor("#202124"))
                    return QBrush(foreground)
            if role == Qt.ItemDataRole.FontRole:
                font = QFont()
                font.setBold(bool(cell.font.bold))
                font.setItalic(bool(cell.font.italic))
                font.setStrikeOut(bool(cell.font.strike))
                font.setUnderline(bool(cell.font.underline))
                if cell.font.sz:
                    font.setPointSizeF(float(cell.font.sz))
                return font
            if role == Qt.ItemDataRole.TextAlignmentRole:
                horizontal = {
                    "left": Qt.AlignmentFlag.AlignLeft,
                    "center": Qt.AlignmentFlag.AlignHCenter,
                    "right": Qt.AlignmentFlag.AlignRight,
                    "justify": Qt.AlignmentFlag.AlignJustify,
                }.get(cell.alignment.horizontal)
                if horizontal is not None:
                    return horizontal | Qt.AlignmentFlag.AlignVCenter
        if role == Qt.ItemDataRole.TextAlignmentRole and isinstance(value, Real) and not isinstance(value, bool):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        return None

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return get_column_letter(section + 1)
        return str(section + 1)

    def flags(self, index: QModelIndex):
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if index.isValid() and self.document.can_edit_cell(index.row(), index.column()):
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def setData(self, index: QModelIndex, value, role=Qt.ItemDataRole.EditRole) -> bool:  # noqa: N802
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        return self.document.edit_cell(index.row(), index.column(), str(value))

    def _apply_value(self, sheet_name: str, row: int, column: int, value, data_type: str) -> None:
        workbook = self.document.workbook
        if workbook is None or sheet_name not in workbook.sheetnames:
            return
        worksheet = workbook[sheet_name]
        cell = worksheet.cell(row=row + 1, column=column + 1)
        cell.value = value
        # Prevent formula-looking user text from becoming a new formula and
        # restore the original scalar type exactly during undo.
        if data_type in {"s", "n"}:
            cell.data_type = data_type
        if worksheet is self.worksheet:
            self._row_search_cache.pop(row, None)
            index = self.index(row, column)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
            self.document._update_detail()

    def row_search_text(self, row: int) -> str:
        cached = self._row_search_cache.get(row)
        if cached is not None:
            return cached
        if self.worksheet is None:
            return ""
        values = []
        for column in range(self.columnCount()):
            cell = self._existing_cell(row, column)
            if cell is not None and cell.value is not None:
                values.append(_display_value(cell.value))
                if cell.data_type == "f":
                    cached_value = self.cached_value(row, column)
                    if cached_value is not None:
                        values.append(_display_value(cached_value))
        result = "\n".join(values).casefold()
        self._row_search_cache[row] = result
        return result

    def nonempty_coordinates(self) -> list[tuple[int, int]]:
        if self.worksheet is None:
            return []
        return sorted(
            (row - 1, column - 1)
            for (row, column), cell in self.worksheet._cells.items()
            if not isinstance(cell, MergedCell) and cell.value is not None
        )


class XlsxFilterModel(QSortFilterProxyModel):
    """A view-only row filter; sorting is intentionally unavailable."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._query = ""
        self.setDynamicSortFilter(False)

    @property
    def query(self) -> str:
        return self._query

    def set_query(self, text: str) -> None:
        query = str(text).strip().casefold()
        if query == self._query:
            return
        self.beginFilterChange()
        self._query = query
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:  # noqa: N802
        if not self._query:
            return True
        source = self.sourceModel()
        return isinstance(source, XlsxTableModel) and self._query in source.row_search_text(source_row)


class XlsxDocument(BaseDocument):
    kind = "XLSX"

    def __init__(self, path, parent=None) -> None:
        source = Path(path).expanduser().resolve()
        if source.suffix.lower() != ".xlsx":
            raise ValueError("Excel 工作簿请使用 .xlsx 文件。")
        super().__init__(source, parent)

        self.original_bytes = b""
        self.workbook = None
        self.cached_workbook = None
        self.sheet_names: list[str] = []
        self.unsupported_parts: list[str] = []
        self.load_warnings: list[str] = []
        self._source_locked = True
        self._complex_locked = False
        self._cache_stale = False
        self._rewritten_requires_recalc = False

        controls = QHBoxLayout()
        controls.addWidget(QLabel("工作表"))
        self.sheet_picker = QComboBox(self)
        self.sheet_picker.setMinimumWidth(180)
        self.sheet_picker.currentTextChanged.connect(self.select_sheet)
        controls.addWidget(self.sheet_picker)
        controls.addSpacing(12)
        controls.addWidget(QLabel("筛选"))
        self.filter_edit = QLineEdit(self)
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setPlaceholderText("仅筛选当前视图，不改动工作簿")
        self.filter_edit.textChanged.connect(self.set_filter_text)
        controls.addWidget(self.filter_edit, 1)
        self.clear_filter_button = QPushButton("清除", self)
        self.clear_filter_button.clicked.connect(self.filter_edit.clear)
        controls.addWidget(self.clear_filter_button)
        self.layout.addLayout(controls)

        self.model = XlsxTableModel(self)
        self.filter_model = XlsxFilterModel(self)
        self.filter_model.setSourceModel(self.model)
        self.table_view = QTableView(self)
        self.table_view.setModel(self.filter_model)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table_view.setWordWrap(False)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSortingEnabled(False)
        self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table_view.horizontalHeader().setDefaultSectionSize(120)
        self.table_view.verticalHeader().setDefaultSectionSize(24)
        self.table_view.selectionModel().currentChanged.connect(lambda *_: self._update_detail())
        self.layout.addWidget(self.table_view, 1)

        self.detail = QPlainTextEdit(self)
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(118)
        self.detail.setPlaceholderText("选择单元格可查看完整内容、公式与现有缓存结果。")
        self.layout.addWidget(self.detail)

        self.undo_stack = QUndoStack(self)
        self.undo_stack.cleanChanged.connect(self._on_clean_changed)
        self.state_changed.connect(self._refresh_edit_state)

        # Every newly opened workbook starts in review-only mode, even when its
        # source path is writable.  A different work-copy path unlocks it.
        self.read_only = True
        QTimer.singleShot(0, self.reload)

    def _read_workbook(self, path: Path, job) -> _LoadedWorkbook:
        raw = path.read_bytes()
        job.check()
        unsupported = _unsupported_package_parts(raw)
        job.check()
        caught: list[str] = []
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            workbook = load_workbook(
                BytesIO(raw), data_only=False, read_only=False, keep_links=True, rich_text=True
            )
            job.check()
            cached = load_workbook(BytesIO(raw), data_only=True, read_only=False, keep_links=True)
            caught = [str(record.message) for record in records]
        return _LoadedWorkbook(raw, workbook, cached, unsupported, caught)

    def reload(self, encoding=None) -> None:
        del encoding
        if not self.path:
            return
        path = self.path
        keep_unlocked = not self._source_locked

        def receive(result: _LoadedWorkbook) -> None:
            self.original_bytes = result.raw
            self.workbook = result.workbook
            self.cached_workbook = result.cached_workbook
            self.sheet_names = list(self.workbook.sheetnames)
            self.unsupported_parts = result.unsupported_parts
            self.load_warnings = result.load_warnings
            destructive_warning = any(
                "not supported" in item.lower() or "will be removed" in item.lower()
                for item in self.load_warnings
            )
            self._complex_locked = bool(self.unsupported_parts or destructive_warning)
            self._source_locked = not keep_unlocked
            self.read_only = self._source_locked or self._complex_locked or is_protected(self.path)
            self._cache_stale = False
            self._rewritten_requires_recalc = False
            self.undo_stack.clear()
            self.undo_stack.setClean()
            self.sheet_picker.blockSignals(True)
            self.sheet_picker.clear()
            self.sheet_picker.addItems(self.sheet_names)
            self.sheet_picker.blockSignals(False)
            if self.sheet_names:
                self.select_sheet(self.sheet_names[0])
            else:
                self.model.set_sheet(None, None)
            self._refresh_edit_state()
            self.update_info()

        self.start_load(lambda job: self._read_workbook(path, job), receive)

    @property
    def current_sheet(self):
        return self.model.worksheet

    def select_sheet(self, name: str) -> bool:
        if self.workbook is None or name not in self.sheet_names:
            return False
        worksheet = self.workbook[name]
        cached = self.cached_workbook[name] if self.cached_workbook is not None and name in self.cached_workbook.sheetnames else None
        self.model.set_sheet(worksheet, cached)
        picker_index = self.sheet_picker.findText(name)
        if picker_index >= 0 and self.sheet_picker.currentIndex() != picker_index:
            self.sheet_picker.blockSignals(True)
            self.sheet_picker.setCurrentIndex(picker_index)
            self.sheet_picker.blockSignals(False)
        self.table_view.clearSelection()
        self.detail.clear()
        self._apply_merged_spans()
        self.update_info()
        return True

    def set_filter_text(self, text: str) -> None:
        self.filter_model.set_query(text)
        self.clear_filter_button.setEnabled(bool(str(text)))
        self._apply_merged_spans()
        self.update_info()

    def _apply_merged_spans(self) -> None:
        self.table_view.clearSpans()
        sheet = self.current_sheet
        if sheet is None or self.filter_model.query:
            return
        for merged in sheet.merged_cells.ranges:
            self.table_view.setSpan(
                merged.min_row - 1,
                merged.min_col - 1,
                merged.max_row - merged.min_row + 1,
                merged.max_col - merged.min_col + 1,
            )

    def source_index(self, view_index: QModelIndex) -> QModelIndex:
        """Map a table-view index to the stable source worksheet coordinate."""
        return self.filter_model.mapToSource(view_index)

    def update_info(self) -> None:
        sheet = self.current_sheet
        sheet_note = ""
        if sheet is not None:
            sheet_note = f"  ｜  {sheet.title}：{sheet.max_row:,} 行 × {sheet.max_column:,} 列"
        if self._complex_locked:
            mode = "复杂工作簿 · 只读；仅可原样另存副本，工作台不会重写其中的绘图或嵌入内容"
        elif self._source_locked or is_protected(self.path):
            mode = "审阅模式 · 只读；另存工作副本后可编辑"
        else:
            mode = "工作副本 · 可编辑基础文本和数值"
        if sheet is not None and bool(sheet.protection.sheet):
            mode += "；当前工作表受保护"
        if sheet is not None and self.filter_model.query and sheet.merged_cells.ranges:
            mode += "；筛选时合并单元格按行显示，仅影响视图"
        if self._cache_stale:
            mode += "；公式缓存可能已过期，请用 Excel 重新计算"
        self.info.setText(mode + sheet_note)

    def _refresh_edit_state(self) -> None:
        if self.model.rowCount() and self.model.columnCount():
            top_left = self.model.index(0, 0)
            bottom_right = self.model.index(self.model.rowCount() - 1, self.model.columnCount() - 1)
            self.model.dataChanged.emit(top_left, bottom_right, [Qt.ItemDataRole.EditRole])

    def can_edit_cell(self, row: int, column: int) -> bool:
        if self.read_only or self.busy or not self.loaded or self.current_sheet is None:
            return False
        if bool(self.current_sheet.protection.sheet):
            return False
        cell = self.model._existing_cell(row, column)
        if isinstance(cell, MergedCell):
            return False
        if cell is None or cell.value is None:
            return True
        if cell.data_type == "f":
            return False
        value = cell.value
        return isinstance(value, (str, Real, Decimal)) and not isinstance(value, bool)

    @staticmethod
    def _parse_edit(text: str, original_cell) -> tuple[object, str]:
        if text == "":
            return None, "n"
        original = None if original_cell is None else original_cell.value
        original_type = None if original_cell is None else original_cell.data_type
        if text.startswith("'"):
            return text[1:], "s"
        # Existing text columns remain text, which protects identifiers and
        # leading zeros from numeric coercion.
        if original_type == "s" or isinstance(original, str):
            return text, "s"
        unsigned = text[1:] if text.startswith(("+", "-")) else text
        if _INTEGER_RE.fullmatch(text):
            if len(unsigned) > 15 or (len(unsigned) > 1 and unsigned.startswith("0")):
                return text, "s"
            try:
                return int(text), "n"
            except ValueError:
                return text, "s"
        if _NUMBER_RE.fullmatch(text):
            try:
                numeric = float(text)
                decimal = Decimal(text)
                if (not math.isfinite(numeric) or len(decimal.as_tuple().digits) > 15
                        or (numeric == 0 and decimal != 0)):
                    return text, "s"
                return numeric, "n"
            except ValueError:
                return text, "s"
        return text, "s"

    def edit_cell(self, row: int, column: int, text: str) -> bool:
        if not self.can_edit_cell(row, column):
            return False
        if len(text) > 32767 or ILLEGAL_CHARACTERS_RE.search(text):
            self.message.emit("未修改：单元格文字最多 32,767 个字符，且不能包含不支持的控制字符。")
            return False
        cell = self.model._existing_cell(row, column)
        old_value = None if cell is None else cell.value
        old_type = "n" if cell is None else cell.data_type
        new_value, new_type = self._parse_edit(text, cell)
        if new_value == old_value and new_type == old_type:
            return False
        self.undo_stack.push(
            _CellEditCommand(
                self.model,
                self.current_sheet.title,
                row,
                column,
                old_value,
                old_type,
                new_value,
                new_type,
            )
        )
        return True

    def _on_clean_changed(self, clean: bool) -> None:
        # The undo-stack clean marker tracks saving, not formula calculation.
        # Once openpyxl has rewritten the package, only a reload of a workbook
        # recalculated by Excel can establish fresh cached formula results.
        self._cache_stale = self._rewritten_requires_recalc or self.undo_stack.index() != 0
        self.mark_dirty(not clean)
        self.update_info()

    def cell_detail(self, row: int, column: int) -> str:
        coordinate = f"{get_column_letter(column + 1)}{row + 1}"
        cell = self.model._existing_cell(row, column)
        if cell is None:
            return f"坐标：{coordinate}\n内容：（空）"
        value = _display_value(cell.value)
        if cell.data_type == "f":
            cached = self.model.cached_value(row, column)
            cached_text = _display_value(cached) if cached is not None else "（工作簿中没有可用缓存）"
            stale = "\n提示：输入单元格已有改动，缓存可能已过期。" if self._cache_stale else ""
            return f"坐标：{coordinate}\n公式：{value}\n现有缓存结果：{cached_text}{stale}"
        return f"坐标：{coordinate}\n类型：{cell.data_type}\n完整内容：{value}"

    def _update_detail(self) -> None:
        view_index = self.table_view.currentIndex()
        source = self.source_index(view_index) if view_index.isValid() else QModelIndex()
        self.detail.setPlainText(self.cell_detail(source.row(), source.column()) if source.isValid() else "")

    def supported_actions(self) -> set[str]:
        if not self.loaded or self.busy:
            return set()
        actions = {"copy", "select_all", "find", "save_as", "reload"}
        if not self.read_only and not self._complex_locked:
            actions |= {"undo", "redo", "save"}
        return actions

    def perform_edit(self, action: str) -> None:
        if action not in self.supported_actions():
            return
        if action == "undo":
            self.undo_stack.undo()
        elif action == "redo":
            self.undo_stack.redo()
        elif action == "select_all":
            self.table_view.selectAll()
            self.table_view.setFocus()
        elif action == "copy":
            self._copy_selection()

    def _copy_selection(self) -> None:
        indexes = self.table_view.selectionModel().selectedIndexes()
        if not indexes:
            return
        rows = sorted({index.row() for index in indexes})
        columns = sorted({index.column() for index in indexes})
        selected = {(index.row(), index.column()): index for index in indexes}
        lines = []
        for row in range(rows[0], rows[-1] + 1):
            fields = []
            for column in range(columns[0], columns[-1] + 1):
                index = selected.get((row, column))
                value = "" if index is None else str(self.filter_model.data(index, Qt.ItemDataRole.DisplayRole) or "")
                fields.append(value.replace("\t", " ").replace("\r\n", "\n").replace("\r", "\n"))
            lines.append("\t".join(fields))
        QApplication.clipboard().setText("\n".join(lines))
        self.table_view.setFocus()

    def find_text(self, text: str) -> None:
        query = str(text).casefold()
        if not query or self.current_sheet is None:
            return
        coordinates = self.model.nonempty_coordinates()
        current_view = self.table_view.currentIndex()
        current_source = self.source_index(current_view) if current_view.isValid() else QModelIndex()
        current = (current_source.row(), current_source.column()) if current_source.isValid() else (-1, -1)
        ordered = [item for item in coordinates if item > current] + [item for item in coordinates if item <= current]
        match = None
        for row, column in ordered:
            cell = self.model._existing_cell(row, column)
            haystacks = [_display_value(cell.value).casefold()]
            if cell.data_type == "f":
                cached = self.model.cached_value(row, column)
                if cached is not None:
                    haystacks.append(_display_value(cached).casefold())
            if any(query in value for value in haystacks):
                match = (row, column)
                break
        if match is None:
            self.message.emit("当前工作表未找到：" + str(text))
            return
        # A row filter may hide the hit. Clearing it changes only the view and
        # keeps the source coordinate used for selection and subsequent edits.
        if self.filter_model.query:
            self.filter_edit.clear()
        source_index = self.model.index(*match)
        view_index = self.filter_model.mapFromSource(source_index)
        self.table_view.setCurrentIndex(view_index)
        self.table_view.scrollTo(view_index, QAbstractItemView.ScrollHint.PositionAtCenter)
        self.table_view.setFocus()

    def save(self, target=None, overwrite_external: bool = False) -> None:
        target_path = Path(target).expanduser().resolve() if target is not None else self.path
        if target_path is None:
            raise ValueError("请先选择保存位置。")
        if target_path.suffix.lower() != ".xlsx":
            raise ValueError("Excel 工作簿请保存为 .xlsx 文件。")
        if is_protected(target_path):
            raise PermissionError("原始数据目录只读，请另存到工作目录。")
        same_path = self.path is not None and target_path == self.path
        if self._source_locked and same_path:
            raise ValueError("已打开的 Excel 处于只读审阅模式，请另存为不同路径的工作副本。")
        if self._complex_locked and self.dirty:
            raise ValueError("该工作簿含工作台不能安全保留的复杂内容，只能原样另存未修改副本。")

        rewrote_workbook = self.dirty
        if rewrote_workbook:
            if self.workbook is None:
                raise ValueError("工作簿尚未成功载入。")
            calculation = getattr(self.workbook, "calculation", None)
            if calculation is not None:
                calculation.fullCalcOnLoad = True
                calculation.forceFullCalc = True
            stream = BytesIO()
            self.workbook.save(stream)
            data = stream.getvalue()
        else:
            data = self.original_bytes

        old_path = self.path
        self.save_bytes(data, target_path, overwrite_external)
        self.original_bytes = data
        if rewrote_workbook:
            self._rewritten_requires_recalc = True
        if self._complex_locked:
            self.read_only = True
        elif old_path is None or target_path != old_path:
            self._source_locked = False
            self.read_only = is_protected(target_path)
        self.undo_stack.setClean()
        self._cache_stale = self._rewritten_requires_recalc or self.undo_stack.index() != 0
        self._refresh_edit_state()
        self.update_info()
        if rewrote_workbook:
            self.message.emit("已保存单元格修改；工作台不计算公式，请用 Excel 重新计算缓存结果。")
        elif self._complex_locked:
            self.message.emit("已原样另存副本；检测到复杂工作簿内容，副本继续以只读方式打开。")
        elif old_path is not None and target_path != old_path:
            self.message.emit("工作副本已创建，可编辑基础文本和数值；公式结果需由 Excel 重新计算。")
