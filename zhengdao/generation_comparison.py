"""Paired offline reconstruction inference; never approve or activate weights."""
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .checkpoint import fingerprint, tree_snapshot, pair_snapshot

WEIGHT = 'pytorch_lora_weights.safetensors'


def compare(base, corpus, adapter, output, parent=None, seed=42, minimum=20, factory=None):
    base, corpus, adapter, output = map(Path, (base, corpus, adapter, output))
    parent = Path(parent) if parent else None
    if type(minimum) is not int or minimum < 1:
        raise ValueError('Invalid minimum')
    folders = sorted((corpus/'holdout').glob('*/'))
    train = sorted((corpus/'train').glob('*/'))
    def history():
        return {k: sorted({json.dumps(r, sort_keys=True) for r in pair_snapshot(v)})
                for k,v in [('train',train),('holdout',folders)]}
    def identity():
        return dict(base=tree_snapshot(base), history=history(), weight=fingerprint(adapter/WEIGHT),
                    metadata=fingerprint(adapter/'training.json'), parent=None if parent is None else
                    dict(weight=fingerprint(parent/WEIGHT),metadata=fingerprint(parent/'training.json')))
    before = identity()
    meta = json.loads((adapter/'training.json').read_text())
    if (not train or not folders or meta.get('status') != 'candidate_unverified'
            or meta.get('base_snapshot') != before['base'] or meta.get('replay_snapshot') != before['history']
            or meta.get('adapter_sha256') != before['weight'] or meta.get('parent_snapshot') != before['parent']):
        raise ValueError('Training identity mismatch')
    if {r['target.png'] for r in pair_snapshot(train)} & {r['target.png'] for r in pair_snapshot(folders)}:
        raise ValueError('Target leakage across splits')
    if factory is None:
        from .xl import XL
        factory = XL
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for label, weights in [('baseline',parent),('candidate',adapter)]:
        engine = factory(base, weights)
        dest = output/label; dest.mkdir()
        for folder in folders:
            def read(name, mode):
                with Image.open(folder/name) as im:
                    return np.array(im.convert(mode))
            source, target, mask = read('source.png','RGB'), read('target.png','RGB'), read('mask.png','L') > 127
            if source.shape != target.shape or mask.shape != source.shape[:2] or not mask.any() or mask.all() or not np.array_equal(source[~mask],target[~mask]):
                raise ValueError('Invalid held-out pair')
            record = json.loads((folder/'edit.json').read_text())
            prompt = record['attempts'][record['selected']]['prompt']
            sample_seed = int.from_bytes(hashlib.sha256(f'{seed}:{folder.name}'.encode()).digest()[:4],'big')
            result = engine.generate(source.copy(),mask.copy(),prompt,'',sample_seed)
            if result.shape != source.shape or result.dtype != np.uint8:
                raise ValueError('Invalid inference output')
            # Match the editor's protected-pixel contract, before saving lossless evidence.
            result = np.where(mask[...,None],result,source)
            Image.fromarray(result).save(dest/(folder.name+'.png'))
            mae = float(np.abs(result.astype(np.float32)-target)[mask].mean())
            row = rows.setdefault(folder.name,dict(id=folder.name,group=record['group'],seed=sample_seed))
            row[label+'_mae'] = mae
            row[label+'_policy'] = list(engine.policies)
        del engine
    if identity() != before:
        raise ValueError('Evaluation inputs changed')
    details = list(rows.values())
    groups = {}
    for row in details:
        group = groups.setdefault(row['group'],dict(wins=0,losses=0,ties=0))
        delta = row['candidate_mae']-row['baseline_mae']
        group['wins' if delta<0 else 'losses' if delta>0 else 'ties'] += 1
    comparable = all(r['baseline_policy']==r['candidate_policy'] for r in details)
    wins = sum(g['wins'] for g in groups.values()); losses = sum(g['losses'] for g in groups.values())
    a = sum(r['baseline_mae'] for r in details)/len(details); b = sum(r['candidate_mae'] for r in details)/len(details)
    report = dict(schema=1,adapter_sha256=before['weight'],identity=before,samples=len(details),minimum=minimum,
                  baseline_mae=a,candidate_mae=b,groups=groups,rows=details,comparable_policy=comparable,
                  reconstruction_screen_passed=comparable and len(details)>=minimum and len(groups)>=2 and b<a and wins>losses and all(g['wins']>=g['losses'] for g in groups.values()),
                  semantic_review_required=True,approved_for_activation=False)
    with (output/'report.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    return report
