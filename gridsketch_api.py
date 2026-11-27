"""Small Python API for the three independent core functions."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'public/src'))
from grid_runtime.processes import configure_source_imports
configure_source_imports()


def generate_diagram(project_file, kind, target, parameters=None):
    """Generate one diagram; return SVG, JSON, and manifest paths."""
    from services.diagram_generation.discovery import load_project
    from services.diagram_generation.contracts import make_request
    from services.diagram_generation.service import handle_request
    return handle_request(make_request('generate', source=load_project(project_file),
                                       kind=kind, target=target, parameters=parameters or {}))


def open_edit_session(svg_file):
    """Open a transactional editor for an SVG with explicit connections."""
    from services.svg_edit.service import EditSession
    return EditSession(Path(svg_file).read_bytes())


def standardize_svg(svg_file, output_file):
    """Standardize a supported electrical SVG and write a separate result."""
    from svg_core import SvgDocument
    source, target = Path(svg_file).resolve(), Path(output_file).resolve()
    if source == target:
        raise ValueError('Choose a separate output file')
    document = SvgDocument.from_bytes(source, source.read_bytes())
    document.correct_topology_defects()
    document.optimize_station_layout()
    document.optimize_layout()
    result = document.validate()
    if not result.ok:
        raise ValueError(result.summary)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(document.to_bytes())
    return {'path': str(target), 'warnings': list(result.warnings)}
