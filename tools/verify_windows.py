"""Run the standalone worker without using the development interpreter's packages."""
from pathlib import Path
import base64
import json
import os
import subprocess
import sys
from uuid import uuid4


def main():
    directory = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/'dist/GridSketch'
    engine = directory/'GridSketchEngine.exe'
    environment = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME', 'GRIDSKETCH_SVG_LAYOUT_CONFIG'):
        environment.pop(name, None)
    def call(role, payload=None, arguments=()):
        process = subprocess.run([str(engine), '--engine', role, *arguments],
                                 input=json.dumps(payload).encode('utf-8') if payload else None,
                                 capture_output=True, timeout=90, env=environment, cwd=directory)
        events = [json.loads(line) for line in process.stdout.decode('utf-8').splitlines() if line.strip()]
        errors = [event for event in events if event.get('type') == 'error']
        if process.returncode or errors:
            raise RuntimeError(str(errors) or process.stderr.decode('utf-8', errors='replace'))
        return next(event for event in reversed(events) if event.get('type') == 'result')
    assert call('probe')['viewer_exists']
    print('PASS standalone probe')
    request = {'schema_version': 1, 'request_id': str(uuid4()), 'action': 'datasets'}
    profiles = call('diagram', request)['datasets']
    source = profiles[0]
    for kind, target in [('single_line', 'DEMO-A'), ('tie_relation', 'DEMO-A'),
                         ('station_total', 'DEMO-SUB'), ('supply_trace', 'TX-A1')]:
        request = {'schema_version': 1, 'request_id': str(uuid4()), 'action': 'generate',
                   'source': source, 'kind': kind, 'target': target, 'parameters': {}}
        result = call('diagram', request)
        assert Path(result['svg_path']).is_file()
        print('PASS standalone diagram', kind)
    raw = (directory/'examples/demo/editable-network.svg').read_bytes()
    request = {'schema_version': 1, 'operation_id': 'svg.standardize', 'request_id': str(uuid4()),
               'source_name': 'editable-network.svg', 'source_base64': base64.b64encode(raw).decode('ascii'), 'parameters': {}}
    result = call('svg-layout', request, ('--output-dir', str(directory/'output/smoke-layout')))
    assert Path(result['artifact']['path']).is_file()
    print('PASS standalone SVG standardization')


if __name__ == '__main__':
    main()
