"""Count Python code lines, excluding comments, blanks, and docstrings."""
from collections import Counter
from pathlib import Path
import ast
import io
import tokenize

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'build', 'dist', 'output', 'temp', '.venv', '__pycache__', 'THIRD_PARTY_LICENSES'}


def count():
    totals = Counter()
    files = Counter()
    for path in ROOT.rglob('*.py'):
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED for part in relative.parts):
            continue
        source = path.read_text(encoding='utf-8-sig')
        tree = ast.parse(source)
        docstrings = set()
        for node in ast.walk(tree):
            body = getattr(node, 'body', None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                docstrings.update(range(body[0].lineno, body[0].end_lineno + 1))
        lines = set()
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type not in {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING}:
                lines.update(range(token.start[0], token.end[0] + 1))
        label = '/'.join(relative.parts[:2]) if relative.parts[0] == 'modules' else relative.parts[0] if len(relative.parts) > 1 else 'root'
        totals[label] += len(lines-docstrings)
        files[label] += 1
    return totals, files


if __name__ == '__main__':
    totals, files = count()
    print('Python code lines: nonblank, noncomment, excluding docstrings')
    for name in sorted(totals):
        print(name, files[name], totals[name])
    print('TOTAL', sum(files.values()), sum(totals.values()))
