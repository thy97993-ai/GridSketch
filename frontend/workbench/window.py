"""Desktop shell for the independent drawing tools."""
from pathlib import Path
from PySide6.QtCore import QSettings, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QPlainTextEdit, QDockWidget, QToolBar
from grid_runtime.paths import application_root, resource_path
from .workspace import Workspace
from .preferences import PreferencesDialog
from .style import apply_theme


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle('GridSketch 配电图工坊')
        self.resize(1380, 900)
        self.setMinimumSize(1000, 680)
        self.workspace = Workspace(settings, self, self)
        self.setCentralWidget(self.workspace)
        self.workspace.route_requested.connect(self.workspace.navigate)
        self.workspace.message.connect(self.log)
        toolbar = QToolBar('工具', self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        for label, callback in [
            ('总览', lambda: self.workspace.navigate('tools')),
            ('布局优化', lambda: self.workspace.navigate('tools/1')),
            ('设备编辑', lambda: self.workspace.navigate('tools/2')),
            ('模型绘图', lambda: self.workspace.navigate('tools/3/single_line')),
            ('打开 SVG', self.choose_svg), ('布局示例', self.open_example), ('编辑示例', self.open_edit_example),
            ('另存 SVG', self.workspace.save_managed_as),
        ]:
            action = QAction(label, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)
        menu = self.menuBar().addMenu('文件')
        menu.addAction('打开 SVG…', self.choose_svg)
        menu.addAction('打开示例', self.open_example)
        menu.addAction('打开结果目录', lambda: self.open_folder(application_root() / 'output'))
        menu.addSeparator()
        menu.addAction('退出', self.close)
        edit = self.menuBar().addMenu('编辑')
        edit.addAction('撤销', lambda: self.workspace.perform_edit('undo'))
        edit.addAction('保存', self.workspace.save_managed)
        edit.addAction('另存为…', self.workspace.save_managed_as)
        self.menuBar().addAction('外观设置', self.show_preferences)
        help_menu = self.menuBar().addMenu('帮助')
        help_menu.addAction('使用说明', lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(resource_path('docs/usage.md')))))
        help_menu.addAction('关于', self.show_about)
        self.messages = QPlainTextEdit(self)
        self.messages.setReadOnly(True)
        self.messages.setMaximumBlockCount(400)
        dock = QDockWidget('消息', self)
        dock.setWidget(self.messages)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.setMaximumHeight(160)
        self.statusBar().showMessage('就绪 · 基础功能可离线使用')
        self.workspace.navigate('tools')

    def log(self, text):
        self.messages.appendPlainText(str(text))
        self.statusBar().showMessage(str(text), 8000)

    def choose_svg(self):
        filename, _ = QFileDialog.getOpenFileName(self, '打开 SVG', '', 'SVG 图纸 (*.svg)')
        if filename:
            self.open_path(filename)

    def open_example(self):
        if self.workspace.navigate('tools/1'):
            self.open_path(resource_path('examples/demo/editable-network.svg'))

    def open_edit_example(self):
        if self.workspace.navigate('tools/2'):
            self.open_path(resource_path('examples/demo/editable-network.svg'))

    def open_path(self, filename):
        path = Path(filename).expanduser().resolve()
        if path.suffix.lower() != '.svg':
            self.log('此入口用于打开 SVG；模型数据请在“模型绘图”中选择。')
            return False
        mode = 'edit' if self.workspace.current_route == 'tools/2' else 'layout'
        if self.workspace.open_svg(path, mode=mode):
            self.workspace.navigate('tools/2' if mode == 'edit' else 'tools/1')
            return True
        return False

    def _find_open_document(self, path):
        doc = self.workspace.svg_document
        return doc if doc is not None and Path(doc.path).resolve() == Path(path).resolve() else None

    def open_folder(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def show_preferences(self):
        dialog = PreferencesDialog(self.settings.value('appearance/theme', 'light'), self)
        def set_theme(theme):
            self.settings.setValue('appearance/theme', theme)
            apply_theme(theme)
            self.workspace.set_theme(theme)
        dialog.theme_applied.connect(set_theme)
        dialog.exec()

    def show_about(self):
        QMessageBox.about(self, '关于 GridSketch', 'GridSketch 0.1.1\n配电网模型驱动绘图、设备编辑与 SVG 布局优化。\n许可证及第三方声明见安装目录。')

    def closeEvent(self, event):
        if not self.workspace.prepare_close():
            event.ignore()
            return
        self.workspace.dispose()
        self.settings.sync()
        event.accept()
