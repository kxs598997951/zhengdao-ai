"""Persist the frozen evaluation split across scene corpus imports."""
import json
from pathlib import Path


def manifest(root, seed, photos, held):
    return dict(schema=1, root=str(Path(root).resolve()), seed=seed,
                holdout_groups=sorted(held), photos=photos)


def load_previous(previous, root, seed):
    if previous is None:
        return None
    data = json.loads((Path(previous) / 'manifest.json').read_text(encoding='utf-8'))
    if data.get('schema') != 1 or data.get('root') != str(Path(root).resolve()) or data.get('seed') != seed:
        raise ValueError('增量导入必须使用相同素材根目录、划分种子及清单版本。')
    held = data['holdout_groups']
    photos = data['photos']
    if not held or not photos or len(set(held)) != len(held):
        raise ValueError('冻结划分清单无效。')
    seen = set()
    for p in photos:
        if p['digest'] in seen or p['split'] != ('holdout' if p['group'] in held else 'train'):
            raise ValueError('冻结划分清单存在重复或分组冲突。')
        seen.add(p['digest'])
    if {p['split'] for p in photos} != {'train', 'holdout'} or {p['group'] for p in photos if p['split']=='holdout'} != set(held):
        raise ValueError('冻结划分缺少训练或留出分组。')
    return data
