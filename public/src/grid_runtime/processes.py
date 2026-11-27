"""Imports and subprocess commands shared by the three tools."""
from pathlib import Path
import sys
from .paths import resource_path, is_compiled
SOURCE_ROOTS = ('.', 'public/src', 'modules/layout', 'modules/editing/src', 'modules/diagrams/src', 'frontend')

def configure_source_imports():
    for relative in SOURCE_ROOTS:
        value = str(resource_path(relative))
        if value not in sys.path:
            sys.path.insert(0, value)

def engine_command(role, *arguments):
    if is_compiled():
        from .paths import application_root
        return [str(application_root() / 'GridSketchEngine.exe'), '--engine', role, *map(str, arguments)]
    executable = Path(sys.executable)
    if executable.name.lower() == 'pythonw.exe':
        executable = executable.with_name('python.exe')
    return [str(executable), '-B', '-u', str(resource_path('launch.py')), '--engine', role, *map(str, arguments)]
