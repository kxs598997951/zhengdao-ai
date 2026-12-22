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


def require_corrected_history(parent, current, root):
    """Permit only audited, field-scoped replacements; never remove unrelated history."""
    root=Path(root).resolve()
    ledger=root/'corrections.json'
    if not ledger.exists():
        return require_history(parent,current)
    edges={}
    for entry in json.loads(ledger.read_text(encoding='utf-8')):
        before,after=entry['before'],entry['after']
        mutable={'answer','model_id','review_revision','automatic_review'}
        if ({k:v for k,v in before.items() if k not in mutable} != {k:v for k,v in after.items() if k not in mutable}
                or 'automatic_review' in after
                or before.get('split')!='train' or before.get('reviewed') is not True
                or not before.get('task','').startswith('photo_field_') or before['answer']==after['answer']):
            raise ValueError('Invalid supervision correction')
        field=before['task'].removeprefix('photo_field_')
        if any(set(r['answer'])!={field} or not isinstance(r['answer'][field],str) for r in (before,after)):
            raise ValueError('Invalid correction field')
        def identifier(row):
            row=dict(row,images=[dict(i,path=str((root/i['path']).resolve())) for i in row['images']])
            return snapshot({'train':[row]},root)['train'][0]
        a,b=identifier(before),identifier(after)
        if a in edges and edges[a]!=b: raise ValueError('Conflicting correction history')
        edges[a]=b
    if not isinstance(parent,dict) or set(parent)!={'train','holdout'}:
        raise ValueError('Invalid parent replay manifest')
    expected=set(current['train'])
    for old in parent['train']:
        seen=set()
        while old not in expected and old in edges and old not in seen:
            seen.add(old); old=edges[old]
        if old not in expected: raise ValueError('Historical training samples missing')
    require_history({'train':[], 'holdout':parent['holdout']},current)
