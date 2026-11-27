"""Build a GUI and console worker sharing one standalone runtime directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = r'''
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules
root = Path(SPECPATH).parent
roots = [root, root/'frontend', root/'public/src', root/'modules/layout', root/'modules/editing/src', root/'modules/diagrams/src']
hidden = []
for package in ('workbench', 'grid_runtime', 'grid_model', 'grid_diagrams', 'svg_editor', 'global_graphics'):
    hidden.extend(collect_submodules(package))
hidden.extend(['svg_core', 'layout_config', 'station_optimizer', 'defect_engine', 'external_router',
               'networkx', 'lxml.etree', 'openpyxl', 'psutil', 'PySide6.QtSvg',
               'PySide6.QtWebEngineWidgets', 'PySide6.QtWebChannel'])
datas = []
for folder in ('frontend', 'public', 'modules', 'services', 'examples', 'docs', 'config', 'THIRD_PARTY_LICENSES'):
    if (root/folder).exists():
        for path in (root/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.key', '.ini'}:
                datas.append((str(path), 'resources/'+path.relative_to(root).parent.as_posix()))
for name in ('launch.py', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md'):
    datas.append((str(root/name), 'resources'))
a = Analysis([str(root/'launch.py')], pathex=[str(p) for p in roots], binaries=[], datas=datas,
             hiddenimports=hidden, hookspath=[], hooksconfig={}, runtime_hooks=[],
             excludes=['PyQt5','PyQt6','PySide2','tkinter','matplotlib','numpy','scipy','pandas','IPython','pytest'], noarchive=False)
# This Qt wheel uses the unversioned ICU API supplied by Windows. A foreign
# ICU found on a developer PATH must not shadow the Windows forwarding DLLs.
a.binaries = [entry for entry in a.binaries
              if Path(entry[0]).name.lower() not in {'icuuc.dll', 'icuin.dll'}
              and not (Path(entry[0]).name.lower().startswith('icudt') and Path(entry[0]).suffix.lower() == '.dll')]
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='GridSketch', debug=False,
          bootloader_ignore_signals=False, strip=False, upx=False, console=False)
engine = EXE(pyz, a.scripts, [], exclude_binaries=True, name='GridSketchEngine', debug=False,
             bootloader_ignore_signals=False, strip=False, upx=False, console=True)
coll = COLLECT(gui, engine, a.binaries, a.datas, strip=False, upx=False, name='GridSketch')
'''


def main():
    for relative in ('.', 'frontend', 'public/src', 'modules/layout', 'modules/editing/src', 'modules/diagrams/src'):
        sys.path.insert(0, str(ROOT/relative))
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    spec = build/'GridSketch.spec'
    spec.write_text(SPEC, encoding='utf-8')
    # The spec imports packages in an isolated analysis process, too.
    import os
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(sys.path)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYINSTALLER_CONFIG_DIR'] = str(build/'cache')
    runtime = Path(sys.executable).resolve().parent
    windows = Path(os.environ.get('SystemRoot', 'C:/Windows'))
    env['PATH'] = os.pathsep.join(str(p) for p in (runtime, runtime/'Library/bin', windows/'System32', windows) if p.is_dir())
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--distpath', str(ROOT/'dist'),
                    '--workpath', str(build/'work'), str(spec)], check=True, cwd=ROOT, env=env)
    import shutil
    target = ROOT/'dist/GridSketch'
    for name in ('README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'requirements.txt'):
        shutil.copy2(ROOT/name, target/name)
    for name in ('docs', 'examples', 'config', 'THIRD_PARTY_LICENSES'):
        shutil.copytree(ROOT/name, target/name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.ini','*.key','__pycache__'))
    print('Standalone package:', target)


if __name__ == '__main__':
    main()
