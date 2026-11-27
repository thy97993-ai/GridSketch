"""Stable process entrypoint for the independent global-layout provider."""
from pathlib import Path
import sys

if "__compiled__" not in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from services.svg_global_layout.layout_worker import main


if __name__ == "__main__":
    raise SystemExit(main())
