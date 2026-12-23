"""Context-aware local reconstruction with bounded multi-view quality gates."""
import json
import secrets
import cv2
import numpy as np
from .core import bounds, Frame, compose
from .cancellation import check


def _overlap(a, b):
    return all(x.start < y.stop and y.start < x.stop for x, y in zip(a,b))


def reconstruction_regions(mask, *, outpaint=False):
    """Merge nearby components, but do not shrink distant edits into one canvas."""
    h,w=mask.shape
    if outpaint:
        return [(slice(0,h),slice(0,w))]
    # Bound connected-component memory even for high-resolution input.
    scale=min(1.,1536/max(h,w))
    sh,sw=max(1,round(h*scale)),max(1,round(w*scale))
    small=mask.astype(np.uint8) if scale==1 else None
    # INTER_AREA on uint8 can erase subpixel foreground. Use a conservative
    # max-support reduction, preserving even a one-pixel target.
    if scale<1:
        small=cv2.resize(mask.astype(np.float32),(sw,sh),interpolation=cv2.INTER_AREA)>0
        small=small.astype(np.uint8)
    count,_,stats,_=cv2.connectedComponentsWithStats(small,connectivity=8)
    if count>65:
        return [bounds(mask,max(96,min(256, min(h,w)//12)))]
    regions=[]
    for x,y,cw,ch,_ in stats[1:]:
        x0=int(x)*w//sw;y0=int(y)*h//sh
        x1=min(w,((int(x+cw)*w+sw-1)//sw));y1=min(h,((int(y+ch)*h+sh-1)//sh))
        pad=max(96,min(384,round(max(x1-x0,y1-y0)*.35)))
        r=(slice(max(0,y0-pad),min(h,y1+pad)),slice(max(0,x0-pad),min(w,x1+pad)))
        while True:
            i=next((i for i,old in enumerate(regions) if _overlap(r,old)),None)
            if i is None:break
            old=regions.pop(i)
            r=tuple(slice(min(a.start,b.start),max(a.stop,b.stop)) for a,b in zip(r,old))
        regions.append(r)
    regions=sorted(regions,key=lambda r:(r[0].start,r[1].start))
    if not regions or len(regions)>8 or sum(int(mask[r].sum()) for r in regions)!=int(mask.sum()):
        return [bounds(mask,max(96,min(256,min(h,w)//12)))]
    return regions


def context_compose(source,candidate,area,work_area,*,feather=0,match=True):
    """Estimate color offset only from context not given to the generator as editable."""
    if candidate.shape!=source.shape or candidate.dtype!=np.uint8:
        raise ValueError('生成候选尺寸或像素格式不正确')
    if match:
        ring=cv2.dilate(work_area.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))).astype(bool)&~work_area
        n=int(ring.sum())
        if n>=32:
            step=max(1,n//40000)
            delta=source[ring][::step].astype(np.int16)-candidate[ring][::step].astype(np.int16)
            median=np.median(delta,axis=0)
            # Skip correction where the model altered context inconsistently.
            if np.max(np.median(np.abs(delta-median),axis=0))<=12:
                candidate=candidate.copy()
                candidate[area]=np.clip(candidate[area].astype(np.int16)+np.rint(np.clip(median,-16,16)).astype(np.int16),0,255).astype(np.uint8)
    return compose(source,candidate,area,feather=feather,match=False)


def detail_windows(area):
    """At most four high-detail views; no random sampling or arbitrary class routing."""
    h,w=area.shape
    if max(h,w)<=768:
        return [(slice(0,h),slice(0,w))]
    # The local overview remains mandatory. Sample native-detail windows at
    # spatially separated high-coverage sites, including thin boundaries.
    size=768
    ys=np.unique(np.linspace(0,max(0,h-size),min(5,max(1,(h+size-1)//size+1)),dtype=int))
    xs=np.unique(np.linspace(0,max(0,w-size),min(5,max(1,(w+size-1)//size+1)),dtype=int))
    candidates=[]
    for y in ys:
        for x in xs:
            r=(slice(int(y),min(h,int(y)+size)),slice(int(x),min(w,int(x)+size)))
            a=area[r];n=int(a.sum())
            if n:
                candidates.append((r,n))
    selected=[]
    while candidates and len(selected)<4:
        def rank(item):
            r,n=item
            y,x=(s.start for s in r)
            if not selected:return n
            distance=min((y-q[0].start)**2+(x-q[1].start)**2 for q in selected)
            return (distance+size**2)*min(n, size**2//8)
        r,_=max(candidates,key=rank)
        selected.append(r);candidates=[a for a in candidates if a[0]!=r]
    return selected


def local_metrics(before,after,area):
    # Numerical evidence, not a learned quality score; do not infer semantics
    # from a texture or color threshold. Downsample only this measurement.
    h,w=area.shape
    s=min(1.,768/max(h,w))
    if s<1:
        size=(max(1,round(w*s)),max(1,round(h*s)))
        before=cv2.resize(before,size,interpolation=cv2.INTER_AREA)
        after=cv2.resize(after,size,interpolation=cv2.INTER_AREA)
        area=cv2.resize(area.astype(np.float32),size,interpolation=cv2.INTER_AREA)>0
    d=cv2.absdiff(before,after).max(axis=2)
    ring=cv2.dilate(area.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~area
    inner=area&~cv2.erode(area.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    def energy(rgb,mask):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
        return round(float(np.abs(cv2.Laplacian(gray,cv2.CV_32F))[mask].mean()),2) if mask.any() else None
    return {'changed_fraction':round(float((d[area]>2).mean()),4) if area.any() else 0.,
            'boundary_energy_before':energy(before,inner),'boundary_energy_after':energy(after,inner),
            'context_energy':energy(before,ring)}


def _detail_pass(j):
    return j['score']>=80 and all(j[k] for k in ('intent','identity_ok','geometry_ok','texture_ok','lighting_ok','seam_ok'))


def _review_pass(j):
    return j['score']>=80 and all(j[k] for k in ('intent','shadow_ok','seam_ok'))


def _prompt_ok(prompt):
    return isinstance(prompt,str) and bool(prompt.strip()) and prompt.isascii()


def enhanced_generate(editor,frame,mask,instruction,plan,evidence,request,images,original,localization,*,padding,reference,feather,match):
    from .quality import run_task,thumbnail,marked,protected_equal,Outcome
    from .scene_context import planning_request
    from .removal import proposal_area,retained_contours
    generator=editor.generator;worker=editor.worker
    regions=reconstruction_regions(mask,outpaint=padding is not None)
    remove=plan['operation']=='remove'
    # Local planning uses actual context; preserve the global operation and original instruction.
    plans=[]
    for i,r in enumerate(regions):
        check()
        if len(regions)==1:
            p=plan
        else:
            src=frame.rgb[r];area=mask[r]
            local_request=request+f'。全景包含多个分离区域，此处仅重建第 {i+1}/{len(regions)} 个红色授权区域。全景操作为 {plan["operation"]}，不得改变。'
            local_images=[('原图',original),('编辑前局部',thumbnail(src)),('红色授权区域',marked(src,area))]
            if reference is not None:local_images.append(('个人风格参考',reference))
            p=run_task(worker,'plan',planning_request(local_request,evidence),local_images)
            if p['operation']!=plan['operation']:
                raise ValueError('局部与全景编辑语义冲突，未修改原图。')
        if not _prompt_ok(p['prompt']):raise ValueError('看图模型未给出可用的英文生成提示。')
        plans.append(p)
    prompts=[p['prompt'] for p in plans];negatives=[p['negative'] for p in plans]
    history=[];best=None
    global_region=bounds(mask,max(160,min(frame.rgb.shape[:2])//10))
    review_request=request+'。以下保护要求为原始需求的辅助观察，不得扩大授权：'+json.dumps({'protect':plan['protect'],'scene':plan['scene'],'shadow':plan['shadow']},ensure_ascii=False)
    for attempt in range(2):
        check();after=frame.rgb.copy();routes=[];local_reviews=[];hard=0;residual=False
        for i,r in enumerate(regions):
            check();src=frame.rgb[r];area=mask[r]
            work=proposal_area(area,attempt) if remove else area.copy()
            if not _prompt_ok(prompts[i]):raise ValueError('修复提示无效，未修改原图。')
            seed=secrets.randbits(48)
            negative='watermark, visible seam, duplicate texture, artifacts, '+negatives[i]
            candidate=generator.generate(src.copy(),work.copy(),prompts[i],negative,seed)
            route=list(generator.policies)
            routes.append({'region':i,'seed':seed,'prompt':prompts[i],'negative':negative,'offload':route,
                           'bounds':[r[1].start,r[0].start,r[1].stop,r[0].stop]})
            patch=context_compose(src,candidate,area,work,feather=feather,match=match)
            del candidate,work
            after[r]=patch
            unchanged=not np.any(src[area]!=patch[area])
            ghost=remove and not unchanged and retained_contours(src,patch,area)
            hard+=int(unchanged or ghost);residual|=bool(ghost)
            # Compare the whole region and up to four actual-resolution details.
            detail_checks=[]
            metrics=local_metrics(src,patch,area)
            windows=[(slice(0,src.shape[0]),slice(0,src.shape[1]))]
            if max(src.shape[:2])>768:windows+=detail_windows(area)
            for j,window in enumerate(windows):
                check()
                b,a,m=src[window],patch[window],area[window]
                local_request=review_request+f'。第 {i+1}/{len(regions)} 个授权区域，'+('局部总览' if j==0 else '原始像素细节')+'；逐项核实完整去除或生成、相邻结构与人物特征、纹理、光影、接缝。数值仅为诊断证据：'+json.dumps(local_metrics(b,a,m),ensure_ascii=False)
                detail_checks.append(run_task(worker,'review_detail',local_request,[('编辑前局部',thumbnail(b)),('红色授权区域',marked(b,m)),('编辑后同位置',thumbnail(a))]))
            local_reviews.append({'region':i,'unchanged':unchanged,'residual':bool(ghost),'metrics':metrics,'reviews':detail_checks,'passed':not unchanged and not ghost and all(map(_detail_pass,detail_checks))})
            del patch
        if not protected_equal(frame.rgb,after,mask):raise ValueError('遮罩外像素校验失败，已阻止导出。')
        judge=run_task(worker,'review',review_request,images+[('结果局部',thumbnail(after[global_region])),('结果全图',thumbnail(after))])
        failed=[r for r in local_reviews if not r['passed']]
        scores=[judge['score']]+[j['score'] for r in local_reviews for j in r['reviews']]
        passed=not hard and not failed and _review_pass(judge)
        raw_score=judge['score'];judge=dict(judge,score=min(scores))
        if hard or failed:
            reasons=[]
            for r in failed:
                if r['unchanged']:reasons.append('区域未发生有效编辑')
                if r['residual']:reasons.append('原目标轮廓可能仍在')
                reasons.extend(j['reason'] for j in r['reviews'] if not _detail_pass(j))
            judge.update(score=min(79,judge['score']),reason=('；'.join(reasons) or '局部复核未通过')[:512])
        # Preserve existing report consumers' selected route while storing every patch route.
        primary=next((r['offload'] for r in routes if r['offload'] and r['offload'][0]=='SD1.5'),routes[0]['offload'])
        entry={'seed':routes[0]['seed'],'prompt':routes[0]['prompt'],'negative':routes[0]['negative'],'judge':judge,'passed':bool(passed),'offload':primary,
               'regions':routes,'local_reviews':local_reviews,'global_score':raw_score,'quality_floor':min(scores)}
        history.append(entry)
        rank=(bool(passed),-hard,-len(failed),int(_review_pass(judge)),min(scores),sum(scores)/len(scores))
        if best is None or rank>best[0]:
            best=(rank,len(history)-1,after)
        del after
        if passed:break
        if attempt==0:
            if callable(getattr(generator,'show',None)):generator.show('局部或全景复核未通过，依据失败证据重新生成；保持授权选区不变')
            # Prefer the most specific failed detail; global review is secondary.
            for i,r in enumerate(local_reviews):
                bad=[j for j in r['reviews'] if not _detail_pass(j)]
                hint=min(bad,key=lambda j:j['score']) if bad else judge
                revised=hint['revised_prompt'].strip()
                if _prompt_ok(revised):prompts[i]=revised
                negatives[i]=hint['negative'] if hint['negative'].isascii() else negatives[i]
                if r['residual']:negatives[i]+=', retained object contour, ghost outline'
    check()
    _,choice,result=best
    return Outcome(frame,mask,Frame(result,frame.icc),{'instruction':instruction,'scene_evidence':evidence,'plan':plan,
        'attempts':history,'selected':choice,'padding':padding,'reference':reference is not None,'localization':localization,
        'passed':history[choice]['passed'],'quality_protocol':'multi_view_v1'})
