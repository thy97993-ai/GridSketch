"""GridSketch 配电图工坊：独立的工程文件工作台。"""

import sys
from pathlib import Path

# Repository-level service contracts are shared with non-UI consumers.
if "__compiled__" not in globals():
    _repository = str(Path(__file__).resolve().parents[2])
    if _repository not in sys.path:
        sys.path.insert(0, _repository)
    _public = str(Path(_repository) / "public/src")
    if _public not in sys.path:
        sys.path.insert(0, _public)

APP_NAME = "GridSketch 配电图工坊"
VERSION = "0.1.1"
