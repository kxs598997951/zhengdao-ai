"""Verify local reviewer files and declared upstream lineage at approval time."""
from pathlib import Path
from types import SimpleNamespace
from .model_identity import vision_identity


def validate(reviewer, meta):
    if reviewer.get('provenance') != 'operator_declared_not_independently_verified':
        raise ValueError('Reviewer provenance required')
    source, evaluated = (reviewer.get(k, '') for k in ('source', 'evaluated_source'))
    if not all(isinstance(s, str) and s.strip() for s in (source, evaluated)) or source.strip().casefold() == evaluated.strip().casefold():
        raise ValueError('Distinct upstream sources required')
    files = reviewer.get('files', {})
    if set(files) != {'model', 'mmproj'} or any(not Path(p).is_absolute() for p in files.values()):
        raise ValueError('Reviewer file evidence required')
    identity = vision_identity(SimpleNamespace(**files))
    if any(reviewer.get(k) != v for k,v in identity.items()):
        raise ValueError('Reviewer files changed')
    hashes = set(meta.get('base_snapshot', {}).values())
    hashes.update((meta.get('parent_snapshot') or {}).values())
    hashes.update(meta.get('adapter_snapshot', {}).values())
    hashes.add(meta.get('adapter_sha256'))
    if not meta.get('base_snapshot') or identity['model_sha256'] in hashes:
        raise ValueError('Reviewer overlaps evaluated weights or missing base evidence')
    return identity
