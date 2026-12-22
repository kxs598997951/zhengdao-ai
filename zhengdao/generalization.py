"""External evaluation inventory, separate from training and frozen holdout."""
import json
from pathlib import Path
from .batch_corpus import digest, signature
from .corpus import decode
from .checkpoint import fingerprint


def inventory(corpus, root, cases, minimum=20):
    corpus, root = Path(corpus).resolve(), Path(root).resolve()
    if root == corpus or root in corpus.parents or corpus in root.parents:
        raise ValueError('Evaluation and training directories must be separate')
    if type(minimum) is not int or minimum < 1 or len(cases) < minimum:
        raise ValueError('Insufficient external cases')
    manifest = corpus/'manifest.json'
    before = fingerprint(manifest)
    records = json.loads(manifest.read_text(encoding='utf-8'))['photos']
    if not records:
        raise ValueError('Missing training inventory')
    known = []
    for d, record in records.items():
        with decode(corpus/'vision'/'images'/(d+'.png')) as im:
            h = signature(im)
            if digest(im) != d or h != record['dhash']:
                raise ValueError('Training photo identity mismatch')
        known.append(h)
    rows, ids, hashes = [], set(), []
    for case in cases:
        for key in ('id','group','scene','subject','intent','question','reviewer','path'):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError('Missing external case field: '+key)
        if case['id'] in ids:
            raise ValueError('Duplicate case ID')
        ids.add(case['id'])
        path = (root/case['path']).resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise ValueError('External image path escapes root')
        sha = fingerprint(path)
        with decode(path) as im:
            d, h = digest(im), signature(im)
            if min(im.size) < 128:
                raise ValueError('External image too small')
        if d in records or any((h^x).bit_count() <= 3 for x in known+hashes):
            raise ValueError('External image duplicates historical or evaluation photo')
        if sha != fingerprint(path):
            raise ValueError('External image changed')
        extra = {}
        if case['intent'] in ('remove', 'fill'):
            from PIL import Image
            import numpy as np
            if not isinstance(case.get('prompt'), str) or not case['prompt'].strip():
                raise ValueError('Edit prompt required')
            mask = (root/case['mask']).resolve(strict=True)
            if root not in mask.parents:
                raise ValueError('Mask escapes root')
            mask_sha = fingerprint(mask)
            with Image.open(mask) as matte, decode(path) as original:
                m = np.asarray(matte.convert('L'))
                if matte.size != original.size or not np.isin(m, [0,255]).all() or not m.any() or (m==255).all():
                    raise ValueError('Invalid edit mask')
            if mask_sha != fingerprint(mask):
                raise ValueError('Mask changed')
            extra = dict(mask=mask.relative_to(root).as_posix(), mask_sha256=mask_sha, prompt=case['prompt'])
        hashes.append(h)
        rows.append(dict({k:case[k] for k in ('id','group','scene','subject','intent','question','reviewer')}, path=path.relative_to(root).as_posix(), sha256=sha, digest=d, dhash=h, **extra))
    if len({r['group'] for r in rows}) < 2 or before != fingerprint(manifest):
        raise ValueError('Insufficient source groups or changed training manifest')
    return dict(schema=1, corpus_sha256=before, minimum=minimum, rows=sorted(rows,key=lambda r:r['id']),
                novelty_claim='external_photo_only', semantic_novelty_verified=False,
                approved_for_activation=False)


def verify(snapshot, corpus, root):
    fields = ('id','group','scene','subject','intent','question','reviewer','path')
    cases = [{k:r[k] for k in fields + (('mask','prompt') if 'mask' in r else ())} for r in snapshot['rows']]
    if inventory(corpus, root, cases, snapshot['minimum']) != snapshot:
        raise ValueError('External evaluation snapshot changed')
    return snapshot
