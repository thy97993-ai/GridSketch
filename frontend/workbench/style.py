"""Application-wide themes, independent of the operating system appearance."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette, QFontDatabase, QFont
from pathlib import Path
import os
from PySide6.QtWidgets import QApplication

from . import APP_NAME

THEMES = {
    "light": dict(window="#f4f6f8", base="#ffffff", alternate="#edf2f6",
                  text="#24364b", muted="#617283", border="#cbd5df",
                  selected="#d1eae7", selected_text="#123f40", accent="#087d77",
                  hover="#086760", button_text="#ffffff", disabled="#8b98a5",
                  warning="#875600", warning_bg="#fff3ce"),
    "dark": dict(window="#1c232d", base="#242e3b", alternate="#2b3644",
                 text="#e1e8f0", muted="#a6b5c6", border="#455367",
                 selected="#245d60", selected_text="#ffffff", accent="#19877f",
                 hover="#219b90", button_text="#ffffff", disabled="#748293",
                 warning="#f2c572", warning_bg="#453a27"),
}


def normalize_theme(value):
    return value if value in THEMES else "light"


def current_theme():
    app = QApplication.instance()
    return normalize_theme(app.property("workbenchTheme") if app else None)


def theme_stylesheet(theme):
    colors = THEMES[normalize_theme(theme)]
    sheet = """
QWidget { color: @text; font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif; font-size: 13px; }
QMainWindow, QDialog, QMessageBox, QStackedWidget, QTabWidget::pane, QTabBar { background: @window; }
QMenuBar, QToolBar, QStatusBar { background: @window; color: @text; }
QMenuBar { padding: 3px 8px; spacing: 5px; border-bottom: 1px solid @border; }
QMenuBar::item { background: transparent; padding: 6px 11px; border-radius: 4px; }
QMenuBar::item:selected, QMenuBar::item:pressed { background: @selected; }
QMenu { background: @base; border: 1px solid @border; padding: 6px; }
QMenu::item { padding: 7px 30px 7px 24px; border-radius: 4px; }
QMenu::item:selected { background: @selected; color: @selected_text; }
QMenu::item:disabled, QWidget:disabled { color: @disabled; }
QMenu::separator { background: @border; height: 1px; margin: 5px 8px; }
QToolBar { border: 0; border-bottom: 1px solid @border; padding: 4px 8px; spacing: 4px; }
QToolButton { color: @text; padding: 6px 10px; border: 1px solid transparent; border-radius: 4px; }
QToolButton:hover { background: @selected; border-color: @border; }
QDockWidget { color: @text; font-weight: 600; }
QDockWidget::title { background: @alternate; padding: 8px 10px; border-bottom: 1px solid @border; }
QWidget#FileBrowserPanel, QWidget#FileNavigation { background: @window; }
QWidget#FileNavigation QToolButton { background: @base; color: @text; border: 1px solid @border;
    border-radius: 4px; padding: 5px 7px; }
QWidget#FileNavigation QToolButton:hover { background: @selected; }
QLabel#CurrentFolderLabel { color: @text; font-weight: 600; padding-left: 3px; }
QAbstractItemView, QPlainTextEdit, QTextEdit, QLineEdit, QComboBox, QAbstractSpinBox {
    background: @base; color: @text; alternate-background-color: @alternate;
    selection-background-color: @selected; selection-color: @selected_text;
    border: 1px solid @border;
}
QLineEdit, QComboBox, QAbstractSpinBox { padding: 5px 7px; border-radius: 4px; }
QLineEdit:focus, QComboBox:focus { border: 1px solid @accent; }
QComboBox QAbstractItemView { background: @base; color: @text; }
QTreeView::item, QListView::item { min-height: 25px; }
QHeaderView, QTableCornerButton::section { background: @alternate; }
QHeaderView::section { background: @alternate; color: @text; padding: 6px;
    border: 0; border-right: 1px solid @border; border-bottom: 1px solid @border; }
QTableView { gridline-color: @border; }
QTabWidget::pane { border: 0; top: -1px; }
QTabBar::tab { background: @alternate; color: @muted; border: 1px solid @border;
    border-bottom: 0; min-width: 118px; padding: 9px 16px; }
QTabBar::tab:selected { background: @base; color: @text; font-weight: 600; }
QTabBar::tab:hover:!selected { background: @selected; }
QPushButton { background: @accent; border: 1px solid @accent; color: @button_text;
    border-radius: 5px; min-width: 84px; padding: 8px 14px; }
QPushButton:hover, QPushButton:pressed { background: @hover; }
QPushButton:disabled { background: @alternate; border-color: @border; color: @disabled; }
QPushButton#svgPanelToggle:!checked { background: @base; color: @text; border-color: @border; }
QPushButton#svgPanelToggle:!checked:hover { background: @selected; border-color: @accent; }
QPushButton#svgPanelToggle:checked { background: @accent; color: @button_text; border-color: @accent; }
QPushButton#svgPanelToggle:checked:hover { background: @hover; }
QStatusBar { border-top: 1px solid @border; }
QStatusBar::item { border: 0; }
QLabel#WelcomeTitle { color: @text; font-size: 32px; font-weight: 700; }
QLabel#WelcomeSubtitle { color: @muted; font-size: 15px; }
QLabel#DocumentNotice { color: @warning; padding: 2px 4px; }
QFrame#ExternalChangeBar { background: @warning_bg; border: 1px solid @warning; border-radius: 4px; }
QFrame#ExternalChangeBar QLabel { color: @warning; }
QFrame#ExternalChangeBar QPushButton { min-width: 70px; padding: 3px 9px; }
QFrame#WelcomeCard { background: @base; border: 1px solid @border; border-radius: 12px; }
QFrame#UnsupportedFileCard { background: @base; border: 1px solid @border; border-radius: 12px; }
QLabel#UnsupportedFileTitle { color: @text; font-size: 22px; font-weight: 700; }
QLabel#UnsupportedFileDescription, QLabel#UnsupportedFilePath { color: @muted; }
QLabel#UnsupportedFileStatus { color: @accent; font-weight: 600; }
QLabel#UnsupportedFileStatus[error="true"] { color: @warning; }
QToolTip { background: @base; color: @text; border: 1px solid @border; padding: 4px; }
"""
    for key in sorted(colors, key=len, reverse=True):
        sheet = sheet.replace("@" + key, colors[key])
    return sheet


def apply_theme(theme):
    theme = normalize_theme(theme)
    app = QApplication.instance()
    if not QFontDatabase.families():
        # Some remote/offscreen Windows sessions do not enumerate system fonts.
        fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
        for filename in ('msyh.ttc', 'segoeui.ttf'):
            if (fonts / filename).is_file():
                QFontDatabase.addApplicationFont(str(fonts / filename))
        app.setFont(QFont('Microsoft YaHei', 10))
    colors = THEMES[theme]
    # Set the platform style before the palette: changing it resets palette roles.
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark if theme == "dark" else Qt.ColorScheme.Light)
    palette = QPalette()
    roles = dict(Window="window", WindowText="text", Base="base", AlternateBase="alternate",
                 Text="text", Button="window", ButtonText="text", ToolTipBase="base",
                 ToolTipText="text", Highlight="selected", HighlightedText="selected_text",
                 PlaceholderText="muted", Link="accent", LinkVisited="accent",
                 Light="base", Midlight="alternate", Mid="border", Dark="border", Shadow="border")
    for role, key in roles.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(colors[key]))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(colors["disabled"]))
    app.setPalette(palette)
    app.setStyleSheet(theme_stylesheet(theme))
    app.setProperty("workbenchTheme", theme)
    return theme
