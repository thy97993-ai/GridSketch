"""One cancellable process per request; stdout contains JSON events only."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

if "__compiled__" not in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services.diagram_generation.service import handle_request


def main():
    output = sys.stdout

    def emit(event_type, **values):
        output.write(json.dumps({"type": event_type, **values}, ensure_ascii=False) + "\n")
        output.flush()

    try:
        request = json.load(sys.stdin)
        # Algorithm progress/debug prints must never corrupt the transport.
        with redirect_stdout(sys.stderr):
            result = handle_request(request, progress=lambda message: emit("progress", message=str(message)))
        emit("result", **result)
        return 0
    except Exception as exc:
        emit("error", message=str(exc) or type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
