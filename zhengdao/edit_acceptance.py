"""Independent end-to-end photo acceptance. Reference masks never enter inference."""
import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from .core import load_image_file, encode
from .cancellation import check, Cancelled


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def inside(root, name):
    p = (root/name).resolve(strict=True)
    if root not in p.parents or not p.is_file():
        raise ValueError('验收文件必须位于独立素材目录内')
    return p


def image(path):
    with path.open('rb') as f:
        return load_image_file(f)


def identity(rgb):
    im = Image.fromarray(rgb)
    data = im.convert('L').resize((9,8), Image.Resampling.LANCZOS).tobytes()
    return (hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest(),
            sum((data[y*9+x]>data[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8)))


def matte(path, shape):
    with Image.open(path) as im:
        if im.format != 'PNG' or im.size != shape[::-1]:
            raise ValueError('标注遮罩必须为与解码原图同尺寸的 PNG')
        m = np.asarray(im.convert('L'))
        if not np.isin(m,[0,255]).all() or not m.any() or (m==255).all():
            raise ValueError('标注遮罩须为非空、非全图的二值遮罩')
        return m==255


def inventory(root, cases, corpora=()):
    root = Path(root).resolve(strict=True)
    known, manifests = [], {}
    for raw in corpora:
        corpus = Path(raw).resolve(strict=True)
        if corpus==root or corpus in root.parents or root in corpus.parents:
            raise ValueError('训练和验收目录必须独立')
        p=corpus/'manifest.json'; before=sha(p)
        records=json.loads(p.read_text(encoding='utf-8'))['photos']
        if isinstance(records,dict): records=[dict(v,digest=k) for k,v in records.items()]
        if not records: raise ValueError('训练清单为空')
        for record in records:
            d,h=record['digest'],record['dhash']
            if not isinstance(d,str) or len(d)!=64 or type(h) is not int or not 0<=h<2**64:
                raise ValueError('训练照片身份无效')
            known.append((d,h))
        if sha(p)!=before: raise ValueError('训练清单在读取时变化')
        manifests[str(p)]=before
    rows=[];ids=set();seen=[]
    for case in cases:
        keys=('id','group','scene','geometry','instruction','intent','source','annotator')
        if any(not isinstance(case.get(k),str) or not case[k].strip() for k in keys):
            raise ValueError('验收案例字段不完整')
        key=case['id']
        if not key.isascii() or not key.replace('-','').replace('_','').isalnum() or len(key)>64 or key in ids:
            raise ValueError('重复或无效案例 ID')
        if case['intent'] not in ('remove','fill','outpaint'):
            raise ValueError('不支持的验收编辑意图')
        ids.add(key);src=inside(root,case['source']);source_sha=sha(src)
        frame=image(src);shape=frame.rgb.shape[:2];d,h=identity(frame.rgb)
        if min(shape)<128 or any(d==x or (h^y).bit_count()<=3 for x,y in known+seen):
            raise ValueError('照片过小或与训练/验收照片重复或近似重复：'+key)
        seen.append((d,h));row={k:case[k] for k in keys};row.update(source=src.relative_to(root).as_posix(),source_sha256=source_sha,digest=d,dhash=h)
        if case['intent']=='outpaint':
            padding=case.get('padding')
            if not isinstance(padding,list) or len(padding)!=4 or any(type(v) is not int or v<0 for v in padding) or not any(padding):
                raise ValueError('扩图案例需要有效的左上右下扩展像素')
            row['padding']=padding
        else:
            for field in ('target','allowed'):
                p=inside(root,case.get(field,case['target'])); m=matte(p,shape)
                row[field]=p.relative_to(root).as_posix();row[field+'_sha256']=sha(p)
                if field=='target':target=m
                elif np.any(target&~m):raise ValueError('目标遮罩必须包含在授权范围内')
        if sha(src)!=source_sha:raise ValueError('原图发生变化')
        rows.append(row)
    if not rows:raise ValueError('没有验收案例')
    coverage={k:len({r[k] for r in rows}) for k in ('group','scene','geometry','intent')}
    complete=len(rows)>=20 and all(coverage[k]>=4 for k in ('group','scene','geometry')) and all(sum(r['intent']==v for r in rows)>=2 for v in ('remove','fill','outpaint'))
    return dict(schema=1,rows=rows,coverage=coverage,coverage_ready=complete,training_manifests=manifests,
                historical_manifest_screen=bool(manifests),semantic_novelty_verified=False)


def localization_metrics(pred,target,allowed):
    if pred.dtype!=np.bool_ or pred.shape!=target.shape or not pred.any():raise ValueError('无效的自动选区')
    intersection=int((pred&target).sum());p=int(pred.sum());t=int(target.sum());spill=int((pred&~allowed).sum())
    iou=intersection/(p+t-intersection);recall=intersection/t;precision=intersection/p
    return dict(iou=iou,recall=recall,precision=precision,spill_pixels=spill,
                passed=iou>=.70 and recall>=.85 and precision>=.90 and spill==0)


def run(root,cases,out,editor,*,corpora=(),model_binding=None,execution='fixture'):
    root=Path(root).resolve();out=Path(out).resolve()
    if root==out or root in out.parents or out in root.parents:raise ValueError('验收结果目录必须与素材目录独立')
    if any(Path(c).resolve()==out or Path(c).resolve() in out.parents or out in Path(c).resolve().parents for c in corpora):raise ValueError('不得将验收结果写入训练目录')
    if execution not in ('fixture','local_models'):raise ValueError('无效执行类型')
    if execution=='local_models' and not model_binding:raise ValueError('真实模型验收必须绑定权重身份')
    snapshot=inventory(root,cases,corpora);out.mkdir(parents=True,exist_ok=False)
    write(out/'inventory.json',snapshot)
    rows=[]
    for case in snapshot['rows']:
        check();key=case['id'];print('验收案例：'+key,flush=True);started=time.monotonic()
        result=dict(id=key,group=case['group'],scene=case['scene'],geometry=case['geometry'],intent=case['intent'])
        try:
            source=image(root/case['source']);original=source.rgb.copy()
            # The target and allowed masks are withheld until after inference.
            item=editor.run(source,case['instruction'],**({'padding':case['padding']} if case['intent']=='outpaint' else {}))
            if not np.array_equal(source.rgb,original):raise ValueError('推理修改了输入原图')
            edited=item.result.rgb;plan=item.report.get('plan',{})
            if case['intent']=='outpaint':
                l,t,r,b=case['padding'];h,w=original.shape[:2]
                if edited.shape!=(h+t+b,w+l+r,3):raise ValueError('扩图尺寸错误')
                protected=np.array_equal(edited[t:t+h,l:l+w],original)
                metrics=None;changed=bool(item.mask.any() and np.any(edited[item.mask]!=item.base.rgb[item.mask]))
            else:
                if edited.shape!=original.shape:raise ValueError('编辑尺寸错误')
                target=matte(root/case['target'],original.shape[:2]);allowed=matte(root/case['allowed'],original.shape[:2])
                metrics=localization_metrics(item.mask,target,allowed)
                protected=np.array_equal(edited[~allowed],original[~allowed])
                changed=bool(np.any(edited[target]!=original[target]))
            path=out/(key+'.png');path.write_bytes(encode(item.result,'png'))
            mask_path=out/(key+'.mask.png');Image.fromarray(item.mask.astype(np.uint8)*255).save(mask_path)
            result.update(status='evaluated',localization=metrics,protected_equal=bool(protected),changed=changed,
                          intent_match=plan.get('operation')==case['intent'],auto_review=item.report.get('passed') is True,
                          output=path.name,output_sha256=sha(path),mask=mask_path.name,mask_sha256=sha(mask_path),
                          report=item.report)
            result['screen_passed']=all((protected,changed,result['intent_match'],result['auto_review'],metrics is None or metrics['passed']))
        except Cancelled:raise
        except Exception as exc:
            result.update(status='failed',error=str(exc),screen_passed=False)
        result['seconds']=round(time.monotonic()-started,3);rows.append(result)
        write(out/'progress.json',dict(total=len(snapshot['rows']),rows=rows))
    if inventory(root,cases,corpora)!=snapshot:raise ValueError('验收素材或训练清单发生变化')
    groups={}
    for row in rows:
        key=row['scene']; group=groups.setdefault(key,dict(samples=0,passed=0))
        group['samples']+=1;group['passed']+=int(row['screen_passed'])
    report=dict(schema=1,execution=execution,model_binding=model_binding,model_binding_verified=False,groups=groups,inventory_sha256=sha(out/'inventory.json'),
                coverage_ready=snapshot['coverage_ready'],historical_manifest_screen=snapshot['historical_manifest_screen'],
                rows=rows,screen_passed=all(r['screen_passed'] for r in rows),human_review_required=True,accepted=False)
    write(out/'report.json',report)
    return report


def human_review(out,reviews,*,reviewer,declared_independent):
    out=Path(out);report=json.loads((out/'report.json').read_text(encoding='utf-8'))
    inv=json.loads((out/'inventory.json').read_text(encoding='utf-8'))
    if report['inventory_sha256']!=sha(out/'inventory.json'):raise ValueError('验收清单已变化')
    if not reviewer.strip() or declared_independent is not True or any(reviewer.strip().casefold()==r['annotator'].strip().casefold() for r in inv['rows']):raise ValueError('需要不同于标注人员的独立审核者声明')
    if len(reviews)!=len(report['rows']) or len({r['id'] for r in reviews})!=len(reviews):raise ValueError('审核必须覆盖全部案例且不能重复')
    by_id={r['id']:r for r in reviews};approved=[]
    fields=('intent','identity','geometry','texture','lighting','seam')
    for row in report['rows']:
        review=by_id.get(row['id'])
        if not review or row['status']!='evaluated' or review.get('output_sha256')!=row['output_sha256'] or sha(out/row['output'])!=row['output_sha256'] or sha(out/row['mask'])!=row['mask_sha256']:
            raise ValueError('审核未绑定全部原始输出')
        if any(type(review.get(k)) is not bool for k in fields) or not isinstance(review.get('reason'),str) or not review['reason'].strip():raise ValueError('审核项目或证据不完整')
        approved.append(all(review[k] for k in fields))
    result=dict(report_sha256=sha(out/'report.json'),reviewer=reviewer,independence='operator_declared',reviews=reviews,
                accepted=report['execution']=='local_models' and report.get('model_binding_verified') is True and bool(report['model_binding']) and report['coverage_ready'] and report['historical_manifest_screen'] and report['screen_passed'] and all(approved))
    if (out/'human-review.json').exists():raise ValueError('已有独立审核记录，不覆盖')
    write(out/'human-review.json',result);return result


def main():
    if len(sys.argv)>1 and sys.argv[1]=='review':
        p=argparse.ArgumentParser(description='记录独立人工验收')
        p.add_argument('--output',type=Path,required=True);p.add_argument('--reviews',type=Path,required=True)
        p.add_argument('--reviewer',required=True);p.add_argument('--declare-independent',action='store_true')
        a=p.parse_args(sys.argv[2:]);result=human_review(a.output,json.loads(a.reviews.read_text(encoding='utf-8')),reviewer=a.reviewer,declared_independent=a.declare_independent)
        print(json.dumps({'accepted':result['accepted']},ensure_ascii=False));return 0 if result['accepted'] else 1
    from .storage import resolve_layout,configure_cache
    from .inference_binding import selection
    from .service import Studio
    from .sam_auto import AutoSAM2
    from .job_guard import lease
    from . import __version__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--models',type=Path);p.add_argument('--personal-dir',type=Path);p.add_argument('--training-corpus',type=Path,action='append',default=[])
    a=p.parse_args();models,data=resolve_layout(models=a.models,personal=a.personal_dir);configure_cache()
    cases=json.loads(a.cases.read_text(encoding='utf-8'))
    with lease(models/'.learning-resource.lock'):
        selected=selection(models,data);studio=Studio(models,predictor=AutoSAM2(models),**selected)
        # Bind every installed weight involved in any permitted dispatch route.
        def binding():
            dirs=[models/k for k in ('sdxl','sd15','sam2.1-tiny','qwen','qwen4','qwen8')]
            if selected['adapter']:dirs.append(Path(selected['adapter']))
            if selected['vision_worker'] is not None:
                dirs.extend([Path(selected['vision_worker'].base),Path(selected['vision_worker'].adapter)])
            files={str(f.resolve()):sha(f) for d in dirs if d.is_dir() for f in sorted(d.rglob('*')) if f.is_file() and f.suffix in ('.gguf','.safetensors','.json')}
            deployment=models/'.deployment.json'
            if deployment.is_file():files[str(deployment.resolve())]=sha(deployment)
            return dict(version=__version__,versions=selected['model_versions'],files=files)
        before=binding()
        if not before['files']:raise ValueError('未发现模型权重')
        report=run(a.root,cases,a.output,studio.require_editor(),corpora=a.training_corpus,model_binding=before,execution='local_models')
        if binding()!=before:
            report.update(screen_passed=False,model_binding=None,error='验收期间模型资产发生变化')
        else:
            report['model_binding_verified']=True
        write(a.output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))
    return 0 if report['screen_passed'] and report['coverage_ready'] else 1


if __name__=='__main__':raise SystemExit(main())
