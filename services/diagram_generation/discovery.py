"""Discover independent project manifests and SQL directories."""
import json
from pathlib import Path


def catalog_identity(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return {key: str(data.get(key, '')) for key in ('schema_name', 'run_id', 'snapshot_id')}


def load_project(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('schema_version') != 1:
        raise ValueError('不支持的项目文件版本')
    selected = data.get('selection', {})
    paths = data.get('paths', {})
    def resolve(value):
        return str((path.parent / value).resolve()) if value else ''
    return {
        'id': str(path), 'label': data.get('name', path.parent.name),
        'run_id': str(selected.get('run_id', path.parent.name)),
        'snapshot_id': str(selected.get('snapshot_id', 'working')),
        'run_status': 'user_input', 'index_path': str(path),
        'dataset_dir': resolve(paths.get('sql_dir', 'sql')),
        'context_artifact': '',
        'feeder_tie_catalog': resolve(paths.get('feeder_tie_catalog', '')),
    }


def discover_datasets(root, *, include_other_snapshots=False):
    root = Path(root).expanduser().resolve()
    if not root.exists():
        return [], [f'项目目录不存在：{root}']
    manifests = [root] if root.is_file() and root.suffix == '.json' else []
    if root.is_dir():
        manifests = sorted(root.glob('*/project.json'))
        if (root / 'project.json').is_file():
            manifests.insert(0, root / 'project.json')
    profiles, warnings = [], []
    for path in manifests:
        try:
            profile = load_project(path)
            if Path(profile['dataset_dir']).is_dir():
                profiles.append(profile)
            else:
                warnings.append(f'{path.name} 指定的 SQL 目录不存在')
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(f'{path.name}：{exc}')
    if not manifests and root.is_dir() and any(root.glob('*.sql')):
        profiles.append({'id': str(root), 'label': root.name, 'dataset_dir': str(root),
                         'run_id': root.name, 'snapshot_id': 'working', 'run_status': 'user_input'})
    return profiles, warnings
