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
from .label_audit import validate_evidence


def files(root):
    result = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p != root/'manifest.json':
            with p.open('rb') as f:
                result[p.relative_to(root).as_posix()] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def prepare(database, output, previous=None, seed=42, side=768, variants=3, auditor=None, mode='joint'):
    from .learning_run import selected_models
    selected = selected_models(mode)
    output = Path(output).resolve()
    if output.exists() or side not in (512,768,1024) or not 1<=variants<=16:
        raise ValueError('需要新目录及有效训练配置')
    settings = dict(seed=seed,side=side,variants=variants)
    if mode != 'joint': settings['mode'] = mode
    old = None
    if previous:
        previous = Path(previous).resolve()
        if previous in output.parents or output in previous.parents:
            raise ValueError('快照目录必须独立')
        old = json.loads((previous/'manifest.json').read_text(encoding='utf-8'))
        historical = dict(old['settings'])
        historical_mode = historical.pop('mode','joint')
        current = dict(settings); current.pop('mode',None)
        if historical != current or not set(selected)<=set(selected_models(historical_mode)) or old['files'] != files(previous):
            raise ValueError('历史快照配置或文件已变化')
    output.parent.mkdir(parents=True,exist_ok=True)
    with connection(database) as db, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        db.execute('BEGIN')
        stage=Path(tmp)/'snapshot'
        if old: shutil.copytree(previous,stage)
        else: (stage/'vision'/'images').mkdir(parents=True)
        records = dict(old['photos']) if old else {}
        candidates, skipped = {}, []
        additions, corrections = {}, {}
        rows=db.execute('''SELECT p.digest,p.source,r.model_id,r.revision,r.answer,r.fields
            FROM photos p LEFT JOIN label_reviews r ON p.digest=r.digest
            AND r.rowid=(SELECT max(s.rowid) FROM label_reviews s WHERE s.digest=p.digest)
            ORDER BY p.digest''')
        for row in rows:
            d=row['digest']; labels={}
            if 'vision' in selected and row['answer'] is not None:
                answer=validate_labels(json.loads(row['answer'])); fields=json.loads(row['fields'])
                if not fields or not set(fields)<=FIELDS.keys(): raise ValueError('无有效审核字段')
                labels={k:answer[k] for k in fields}
            auto={}
            if 'vision' in selected and auditor is not None and (d not in records or records[d]['split']=='train'):
                missing=set(FIELDS)-set(labels)-set(records.get(d,{}).get('labels',{}))
                if missing:
                    with decode(Path(row['source'])) as im:
                        if digest(im)!=d: raise ValueError('原图已变化')
                        for k,e in auditor(db,im,d).items():
                            if k in missing:
                                auto[k]=validate_evidence(e,k,e['value'],d)
                                labels[k]=e['value']
            if d in records:
                prior=records[d]['labels']
                changed={k:v for k,v in labels.items() if k in prior and prior[k]!=v}
                if changed:
                    if records[d]['split']=='holdout':
                        raise ValueError('冻结验证标签需要独立重新评估，不能自动替换：'+d)
                    corrections[d]=dict(labels=changed,model_id=row['model_id'],revision=row['revision'])
                extra={k:v for k,v in labels.items() if k not in prior}
                if extra:
                    if records[d]['split']=='holdout':
                        skipped.append(dict(digest=d,reason='frozen_holdout_feedback'))
                    else:
                        additions[d]=dict(labels=extra,model_id=row['model_id'],revision=row['revision'],auto=auto)
                continue
            with decode(Path(row['source'])) as im:
                if digest(im)!=d: raise ValueError('原图已变化')
                h=signature(im)
            candidates[d]=dict(source=row['source'],dhash=h,labels=labels,model_id=row['model_id'],revision=row['revision'],auto=auto)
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
        reviewed_groups=[g for g in groups if any(candidates[d]['labels'] for d in g)]
        split_groups = reviewed_groups if 'vision' in selected else groups
        if not old and len(split_groups)<2:
            raise ValueError('首次视觉训练需要至少两个不同的已审核图像分组' if 'vision' in selected else '首次生成训练需要至少两个不同的图像分组')
        held={min(g) for g in split_groups[:max(1,len(split_groups)//5)]} if not old else set()
        def write_labels(stream,d,p,group,split):
            for k,v in sorted(p['labels'].items()):
                row=dict(split=split,group=group,task='photo_field_'+k,question='仅标注字段：'+k,images=[dict(path='images/'+d+'.png',label='原图')],answer={k:v},reviewed=True,source_digest=d,model_id=p['model_id'],review_revision=p['revision'])
                if k in p.get('auto',{}):
                    row['automatic_review']=p['auto'][k]
                    row['model_id']=p['auto'][k]['teacher']['id']
                    row['review_revision']=None
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        dataset=stage/'vision'/'dataset.jsonl'
        ledger=stage/'vision'/'corrections.json'
        if corrections:
            history=json.loads(ledger.read_text(encoding='utf-8')) if ledger.exists() else []
            rewritten=[]; seen=set()
            for line in dataset.read_text(encoding='utf-8').splitlines():
                row=json.loads(line); d=row.get('source_digest'); k=row['task'].removeprefix('photo_field_')
                patch=corrections.get(d)
                if patch and k in patch['labels']:
                    if row['split']!='train' or (d,k) in seen or row['answer']!={k:records[d]['labels'][k]}:
                        raise ValueError('历史监督记录不一致')
                    new=dict(row,answer={k:patch['labels'][k]},model_id=patch['model_id'],review_revision=patch['revision'])
                    new.pop('automatic_review',None)
                    history.append(dict(before=row,after=new)); seen.add((d,k)); row=new
                rewritten.append(json.dumps(row,ensure_ascii=False))
            if seen!={(d,k) for d,p in corrections.items() for k in p['labels']}:
                raise ValueError('历史监督缺失')
            dataset.write_text('\n'.join(rewritten)+'\n',encoding='utf-8')
            ledger.write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
            for d,p in corrections.items():
                records[d]['labels'].update(p['labels'])
                for k in p['labels']: records[d].get('auto',{}).pop(k,None)
        with dataset.open('a',encoding='utf-8') as stream:
            for d,p in additions.items():
                record=records[d]
                write_labels(stream,d,p,record['group'],record['split'])
                record['labels'].update(p['labels'])
                if p.get('auto'): record.setdefault('auto',{}).update(p['auto'])
            for g in groups:
                split='holdout' if min(g) in held else 'train'
                if old and any((candidates[d]['dhash']^p['dhash']).bit_count()<=3 for d in g for p in records.values() if p['split']=='holdout'):
                    skipped.extend(dict(digest=d,reason='near_frozen_holdout') for d in g); continue
                for d in sorted(g):
                    p=candidates[d]; group='photo:'+min(g)
                    with decode(Path(p['source'])) as im:
                        if digest(im)!=d: raise ValueError('原图已变化')
                        name='images/'+d+'.png'; im.save(stage/'vision'/name)
                    if 'generation' in selected:
                        write_samples(stage/'vision',stage/'generation',dict(path=name,digest=d,group=group,split=split),side,variants,seed)
                    write_labels(stream,d,p,group,split)
                    records[d]=dict(p,group=group,split=split)
                    if not p.get('auto'): records[d].pop('auto',None)
        if not all(any(p['split']==s for p in records.values()) for s in ('train','holdout')): raise ValueError('缺少训练或留出数据')
        manifest=dict(settings=settings,photos=records,files=files(stage),split_provisional=True,skipped=skipped)
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        if output.exists(): raise ValueError('禁止覆盖旧快照')
        stage.rename(output)
    return dict(photos=len(records),added=len(records)-len(old['photos'] if old else {}),corrected_fields=sum(len(p['labels']) for p in corrections.values()),new_reviewed_fields=sum(len(p['labels']) for p in additions.values()),skipped=skipped)
