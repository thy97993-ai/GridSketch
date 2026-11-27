"""Start GridSketch or an isolated calculation worker."""
from pathlib import Path
import multiprocessing
import sys


def main():
    multiprocessing.freeze_support()
    compiled = bool(getattr(sys, 'frozen', False))
    root = Path(sys._MEIPASS) / 'resources' if compiled else Path(__file__).resolve().parent
    for relative in ('.', 'public/src', 'frontend'):
        sys.path.insert(0, str(root / relative))
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    from grid_runtime.processes import configure_source_imports
    configure_source_imports()
    if len(sys.argv) > 1 and sys.argv[1] == '--engine':
        del sys.argv[1]
        from grid_runtime.engine import main as engine_main
        return engine_main()
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QApplication
    from grid_runtime.paths import config_path
    from workbench.window import MainWindow
    from workbench.style import apply_theme
    app = QApplication(sys.argv)
    app.setApplicationName('GridSketch')
    app.setOrganizationName('GridSketch')
    path = config_path('workbench.ini')
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    apply_theme(settings.value('appearance/theme', 'light'))
    window = MainWindow(settings)
    window.show()
    for filename in sys.argv[1:]:
        if Path(filename).is_file():
            QTimer.singleShot(0, lambda p=filename: window.open_path(p))
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
