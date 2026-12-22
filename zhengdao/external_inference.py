"""Offline external evaluation using the actual inference entry points."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .checkpoint import fingerprint, tree_snapshot
from .vision_validation import base_snapshot, adapter_snapshot, verify_candidate
from .evaluation_gate import evaluate
from .generalization import verify


def model_binding(kind, base, adapter, parent):
    if kind == 'vision':
        files = base_snapshot(base)
        meta = verify_candidate(adapter, files)
        previous = adapter_snapshot(parent) if parent else None
        if parent:
            verify_candidate(parent, files)
        current = adapter_snapshot(adapter)
    elif kind == 'generation':
        files = tree_snapshot(base)
        def weights(path):
            return fingerprint(path/'pytorch_lora_weights.safetensors')
        meta = json.loads((adapter/'training.json').read_text())
        current = {'weight': weights(adapter)}
        if meta.get('base_snapshot') != files or meta.get('adapter_sha256') != current['weight']:
            raise ValueError('Generation candidate mismatch')
        previous = dict(weight=weights(parent), metadata=fingerprint(parent/'training.json')) if parent else None
    else:
        raise ValueError('Unknown model kind')
    if meta.get('parent_snapshot') != previous or meta.get('status') != 'candidate_unverified':
        raise ValueError('Candidate lineage mismatch')
    return dict(base=files, current=current, parent=previous, metadata=fingerprint(adapter/'training.json'))


def reviewer_binding(worker, source, evaluated_source, binding):
    from .model_identity import vision_identity
    if not source.strip() or not evaluated_source.strip() or source.strip().casefold() == evaluated_source.strip().casefold():
        raise ValueError('Distinct declared upstream model sources required')
    identity = vision_identity(worker)
    hashes = list(binding['base'].values()) + list(binding['current'].values()) + list((binding['parent'] or {}).values())
    if identity['model_sha256'] in hashes:
        raise ValueError('Reviewer weights overlap evaluated model')
    return dict(identity, source=source, evaluated_source=evaluated_source,
                provenance='operator_declared_not_independently_verified',
                files=dict(model=str(Path(worker.model).resolve()), mmproj=str(Path(worker.mmproj).resolve()))), hashes


def vision_pairs(base, adapter, parent, rows, root, max_tokens):
    from .vision_validation import predict
    from .adaptive_training import run_adaptive, vision_footprint
    inputs = [dict(task='scene', question=r['question'], images=[dict(path=str(root/r['path']),label='照片')]) for r in rows]
    def run(plan):
        return predict(base,parent,inputs,max_tokens,plan), predict(base,adapter,inputs,max_tokens,plan)
    a,b = run_adaptive(vision_footprint(base),run)
    if len(a) != len(rows) or len(b) != len(rows):
        raise ValueError('Incomplete vision predictions')
    return {r['id']:(x,y,True) for r,x,y in zip(rows,a,b)}


def generation_pairs(base, adapter, parent, rows, root, output, factory=None):
    if factory is None:
        from .xl import XL
        factory = XL
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for i,row in enumerate(rows):
        with Image.open(root/row['path']) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert('RGB'))
        h,w = rgb.shape[:2]
        mask = np.zeros((h,w),bool); mask[h//3:2*h//3,w//3:2*w//3] = True
        if row.get('intent') in ('remove','fill'):
            with Image.open(root/row['mask']) as matte:
                mask = np.asarray(matte.convert('L')) == 255
        src = rgb.copy(); src[mask] = 0
        seed = int.from_bytes(hashlib.sha256(row['id'].encode()).digest()[:4],'big')
        prompt = 'Reconstruct the missing region naturally, matching the surrounding structure, texture and light.'
        if row.get('intent') in ('remove','fill'):
            prompt = row['prompt']
        images, policies = [], []
        for label,weight in [('baseline',parent),('candidate',adapter)]:
            engine = factory(base,weight)
            result = engine.generate(src.copy(),mask.copy(),prompt,'',seed)
            if result.shape != rgb.shape or result.dtype != np.uint8:
                raise ValueError('Invalid generated image')
            path = output/f'{i:06d}-{label}.png'
            Image.fromarray(np.where(mask[...,None],result,rgb)).save(path)
            images.append(path); policies.append(tuple(engine.policies))
        results[row['id']] = (*images, bool(policies[0]) and policies[0]==policies[1])
    return results


def run(snapshot, corpus, root, kind, base, adapter, parent, primary, worker,
        reviewer_source, evaluated_source, output):
    base,adapter,root,output = map(Path,(base,adapter,root,output))
    parent = Path(parent) if parent else None
    verify(snapshot,corpus,root)
    binding = model_binding(kind,base,adapter,parent)
    reviewer,hashes = reviewer_binding(worker,reviewer_source,evaluated_source,binding)
    from .semantic_evaluation import local_judge
    judge,identity = local_judge(worker)
    if any(reviewer[k]!=v for k,v in identity.items()):
        raise ValueError('Reviewer changed')
    rows = snapshot['rows']
    if kind == 'vision':
        meta = json.loads((adapter/'training.json').read_text())
        pairs = vision_pairs(base,adapter,parent,rows,root,meta['max_tokens'])
    else:
        if any(r['intent'] not in ('reconstruction','remove','fill') for r in rows):
            raise ValueError('External generation runner requires reconstruction, remove or fill')
        pairs = generation_pairs(base,adapter,parent,rows,root,output.with_suffix('.images'))
    if binding != model_binding(kind,base,adapter,parent):
        raise ValueError('Inference weights changed')
    def paired(row,path):
        return pairs[row['id']]
    return evaluate(snapshot,corpus,root,kind,adapter,primary,judge,reviewer,hashes,paired,output)
