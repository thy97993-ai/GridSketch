"""Render a portable preview from the independently generated example model."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gridsketch_api import generate_diagram


def main():
    result = generate_diagram(ROOT/'examples/demo/project.json', 'single_line', 'DEMO-A')
    text = Path(result['svg_path']).read_text(encoding='utf-8')
    roots = {str(ROOT), ROOT.as_posix(),
             json.dumps(str(ROOT), ensure_ascii=False)[1:-1],
             json.dumps(str(ROOT), ensure_ascii=True)[1:-1]}
    for value in sorted(roots, key=len, reverse=True):
        text = text.replace(value, '.')
    (ROOT/'examples/demo/single-line.svg').write_text(text, encoding='utf-8')
    print('Portable example SVG refreshed')


if __name__ == '__main__':
    main()
