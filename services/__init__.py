"""UI-independent business service contracts and provider adapters."""
from pathlib import Path
import sys

if "__compiled__" not in globals():
    _public = str(Path(__file__).resolve().parents[1] / "public/src")
    if _public not in sys.path:
        sys.path.insert(0, _public)
