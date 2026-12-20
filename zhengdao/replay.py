"""Keep historical supervision and the independent evaluation set frozen."""
import hashlib
import json
from pathlib import Path
from .checkpoint import fingerprint


def snapshot(rows, root):
    root = Path(root).resolve()
    result = {}
    for split, items in rows.items():
        ids = set()
        for row in items:
            # Paths are relative to the manifest, and all pixel files are hashed.
            canonical = dict(row)
            canonical['images'] = [dict(item, path=Path(item['path']).resolve().relative_to(root).as_posix(),
                                        sha256=fingerprint(item['path'])) for item in row['images']]
            ids.add(hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False,
                                              allow_nan=False).encode()).hexdigest())
        result[split] = sorted(ids)
    return result


def require_history(parent, current):
    if not isinstance(parent, dict) or set(parent) != {'train', 'holdout'}:
        raise ValueError('Parent lacks a replay manifest; start a separately evaluated training lineage')
    if set(parent['holdout']) != set(current['holdout']):
        raise ValueError('Frozen holdout changed')
    if not set(parent['train']).issubset(current['train']):
        raise ValueError('Historical training samples missing; replay is required')
