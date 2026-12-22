"""Incremental paired visual and reconstruction corpus; no model activation."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from .batch_corpus import digest, signature, write_samples
from .corpus import decode
from .label_review import connection
from .photo_labels import validate_labels, FIELDS


def files(root):
    result = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p != root/'manifest.json':
            with p.open('rb') as f:
                result[p.relative_to(root).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def prepare(database, output, previous=None, seed=42, side=768, variants=3):
    output = Path(output).resolve()
    if output.exists() or side not in (512,768,1024) or not 1<=variants<=16:
        raise ValueError('需要新目录及有效训练配置')
    settings = dict(seed=seed,side=side,variants=variants)
    old = None
    if previous:
        previous = Path(previous).resolve()
        if previous in output.parents or output in previous.parents:
            raise ValueError('快照目录必须独立')
        old = json.loads((previous/'manifest.json').read_text(encoding='utf-8'))
        if old['settings'] != settings or old['files'] != files(previous):
            raise ValueError('历史快照配置或文件已变化')
    output.parent.mkdir(parents=True,exist_ok=True)
    with connection(database) as db, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        db.execute('BEGIN')
        stage=Path(tmp)/'snapshot'
        if old: shutil.copytree(previous,stage)
        else: (stage/'vision'/'images').mkdir(parents=True)
        records = dict(old['photos']) if old else {}
        candidates, skipped = {}, []
        rows=db.execute('''SELECT p.digest,p.source,r.model_id,r.revision,r.answer,r.fields
            FROM photos p JOIN label_reviews r ON p.digest=r.digest
            WHERE r.rowid=(SELECT max(s.rowid) FROM label_reviews s WHERE s.digest=p.digest)
            ORDER BY p.digest''')
        for row in rows:
            d=row['digest']; answer=validate_labels(json.loads(row['answer'])); fields=json.loads(row['fields'])
            if not fields or not set(fields)<=FIELDS.keys(): raise ValueError('无有效审核字段')
            if d in records:
                if any(records[d]['labels'].get(k)!=answer[k] for k in fields): skipped.append(dict(digest=d,reason='historical_feedback_changed_requires_new_lineage'))
                continue
            with decode(Path(row['source'])) as im:
                if digest(im)!=d: raise ValueError('原图已变化')
                h=signature(im)
            candidates[d]=dict(source=row['source'],dhash=h,labels={k:answer[k] for k in fields},model_id=row['model_id'],revision=row['revision'])
        # Flat mixed folders have no reliable session metadata. Cluster near duplicates;
        # the resulting split is provisional, not independent real-world acceptance.
        groups=[]
        for d in sorted(candidates):
            h=candidates[d]['dhash']
            matches=[g for g in groups if any((h^candidates[x]['dhash']).bit_count()<=3 for x in g)]
            merged=[d]
            for g in matches: merged.extend(g); groups.remove(g)
            groups.append(merged)
        groups.sort(key=lambda g:hashlib.sha256(f'{seed}:{min(g)}'.encode()).digest())
        if not old and len(groups)<2: raise ValueError('需要至少两个不同图像分组')
        held=max(1,len(groups)//5) if not old else 0
        with (stage/'vision'/'dataset.jsonl').open('a',encoding='utf-8') as stream:
            for i,g in enumerate(groups):
                split='holdout' if i<held else 'train'
                if old and any((candidates[d]['dhash']^p['dhash']).bit_count()<=3 for d in g for p in records.values() if p['split']=='holdout'):
                    skipped.extend(dict(digest=d,reason='near_frozen_holdout') for d in g); continue
                for d in sorted(g):
                    p=candidates[d]; group='photo:'+min(g)
                    with decode(Path(p['source'])) as im:
                        if digest(im)!=d: raise ValueError('原图已变化')
                        name='images/'+d+'.png'; im.save(stage/'vision'/name)
                    write_samples(stage/'vision',stage/'generation',dict(path=name,digest=d,group=group,split=split),side,variants,seed)
                    for k,v in sorted(p['labels'].items()):
                        row=dict(split=split,group=group,task='photo_field_'+k,question='仅标注字段：'+k,images=[dict(path=name,label='原图')],answer={k:v},reviewed=True,source_digest=d,model_id=p['model_id'],review_revision=p['revision'])
                        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                    records[d]=dict(p,group=group,split=split)
        if not all(any(p['split']==s for p in records.values()) for s in ('train','holdout')): raise ValueError('缺少训练或留出数据')
        manifest=dict(settings=settings,photos=records,files=files(stage),split_provisional=True,skipped=skipped)
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        if output.exists(): raise ValueError('禁止覆盖旧快照')
        stage.rename(output)
    return dict(photos=len(records),added=len(records)-len(old['photos'] if old else {}),skipped=skipped)
