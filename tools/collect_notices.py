"""Collect original dependency license texts for a release build."""
from importlib import metadata
from pathlib import Path
from urllib.request import Request, urlopen
import io
import json
import tarfile
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'THIRD_PARTY_LICENSES'


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'GridSketch-release/0.1'}), timeout=40) as response:
        return response.read()


def main():
    DEST.mkdir(exist_ok=True)
    records = []
    for name in ('PySide6', 'PySide6_Essentials', 'PySide6_Addons', 'shiboken6', 'networkx', 'lxml', 'openpyxl', 'psutil', 'et_xmlfile'):
        package = metadata.distribution(name)
        folder = DEST/name
        folder.mkdir(exist_ok=True)
        for item in package.files or ():
            if any(token in str(item).lower() for token in ('license', 'copying', 'notice')):
                path = Path(package.locate_file(item))
                if path.is_file():
                    (folder/path.name).write_bytes(path.read_bytes())
        records.append((name, package.version, str(package.metadata.get('License-Expression') or package.metadata.get('License') or 'See license files')))
    for filename, url in {
        'LGPL-3.0.txt': 'https://www.gnu.org/licenses/lgpl-3.0.txt',
        'GPL-3.0.txt': 'https://www.gnu.org/licenses/gpl-3.0.txt',
        'GPL-2.0.txt': 'https://www.gnu.org/licenses/gpl-2.0.txt',
        'Python-3.11-LICENSE.txt': 'https://raw.githubusercontent.com/python/cpython/v3.11.13/LICENSE',
    }.items():
        (DEST/filename).write_bytes(fetch(url))
    # The installed openpyxl wheel omits the license file; use its published
    # source distribution rather than reconstructing an attribution notice.
    info = json.loads(fetch('https://pypi.org/pypi/openpyxl/3.1.5/json'))
    url = next(item['url'] for item in info['urls'] if item['packagetype'] == 'sdist')
    with tarfile.open(fileobj=io.BytesIO(fetch(url)), mode='r:gz') as archive:
        for member in archive.getmembers():
            if member.isfile() and Path(member.name).name.lower() in {'licence.rst', 'license', 'license.txt', 'licence'}:
                (DEST/'openpyxl'/Path(member.name).name).write_bytes(archive.extractfile(member).read())
    text = '# Third-party notices\n\n'
    text += 'The project MIT license does not relicense the following dependencies or the Python/Qt runtime. Original license texts are retained in THIRD_PARTY_LICENSES.\n\n'
    text += '| Component | Version | Declared license |\n| --- | --- | --- |\n'
    for name, version, license_name in records:
        text += f'| {name} | {version} | {license_name.replace(chr(10), " ")} |\n'
    text += '\nQt/PySide components are used under their applicable open-source terms. The standalone package keeps the shared libraries separate. Users may replace or rebuild those libraries under the applicable terms; no project condition prohibits debugging modifications to them. Qt itself and Chromium also include third-party components with their own notices.\n'
    text += '\nQt licensing and source references: https://doc.qt.io/qtforpython-6/licenses.html ; https://code.qt.io/cgit/pyside/pyside-setup.git/ ; https://code.qt.io/cgit/qt/qtbase.git/ ; https://code.qt.io/cgit/qt/qtwebengine.git/ . Match the distributed component version when obtaining or rebuilding source.\n'
    text += '\nChromium notices exported from the bundled Qt WebEngine are in THIRD_PARTY_LICENSES/QtWebEngine/ChromiumCredits.html when present. GNU and Python license texts were retrieved from their official sites. openpyxl licensing was retrieved from the source distribution published through its PyPI project.\n'
    text += '\nThe project contains newly constructed geometric glyphs and synthetic examples. It does not distribute external sample drawings, model datasets, private API keys, or developer identity lists. System fonts are used in place and are not redistributed.\n'
    (ROOT/'THIRD_PARTY_NOTICES.md').write_text(text, encoding='utf-8')
    print('Collected dependency license texts:', len(records))


if __name__ == '__main__':
    main()
