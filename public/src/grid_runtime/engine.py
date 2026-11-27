"""Run an isolated calculation worker without loading the UI."""
import importlib
import json
import sys
from .paths import application_root, resource_path
from .processes import configure_source_imports
WORKERS = {'diagram': 'services.diagram_generation.worker', 'svg-layout': 'services.svg_layout.layout_worker', 'svg-global-layout': 'services.svg_global_layout.layout_worker'}

def main():
    configure_source_imports()
    role = sys.argv[1] if len(sys.argv) > 1 else ''
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if role == 'probe':
        print(json.dumps({'type': 'result', 'application_root': str(application_root()), 'viewer_exists': resource_path('frontend/viewer/viewer.html').is_file()}), flush=True)
        return 0
    if role not in WORKERS:
        raise ValueError('Unknown worker role: ' + role)
    return importlib.import_module(WORKERS[role]).main()
