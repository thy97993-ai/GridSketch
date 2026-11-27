"""Paths for source and standalone installations."""
from pathlib import Path
import sys

def is_compiled():
    return bool(getattr(sys, 'frozen', False))

def application_root():
    return Path(sys.executable).resolve().parent if is_compiled() else Path(__file__).resolve().parents[3]

def resource_path(relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Resources must be installation-relative')
    root = Path(sys._MEIPASS) / 'resources' if is_compiled() else application_root()
    return root / relative

def config_path(name, *, source_relative=None):
    if Path(name).name != name:
        raise ValueError('Configuration name must be a filename')
    return application_root() / 'config' / name
