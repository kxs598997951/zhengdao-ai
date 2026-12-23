"""Bounded class-independent SAM prompts and per-component refinement."""
import cv2
import numpy as np


class SegmentationRejected(ValueError):
    """A valid model invocation could not produce a safe semantic mask."""


def prompts(region, support):
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(distance.argmax(), region.shape)
    points = [(int(x), int(y))]
    # Spread foreground points along the interior, including long thin shapes.
    ys, xs = np.nonzero(region & (distance >= max(1., float(distance.max())*.45)))
    if len(xs):
        for _ in range(3):
            separation = np.min(np.stack([(xs-px)**2+(ys-py)**2 for px,py in points]), axis=0)
            i = int(separation.argmax())
            if separation[i] < max(4., float(distance.max())**2):
                break
            points.append((int(xs[i]), int(ys[i])))
    labels = [1]*len(points)
    # Nearby negative points in four spatial sectors, never inside support.
    dy, dx = np.nonzero(~support)
    if len(dx):
        for sx, sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            indices = np.flatnonzero(((dx-x)*sx >= 0) & ((dy-y)*sy >= 0))
            if len(indices):
                k = indices[((dx[indices]-x)**2+(dy[indices]-y)**2).argmin()]
                p = (int(dx[k]),int(dy[k]))
                if p not in points:
                    points.append(p); labels.append(0)
    return np.asarray(points,np.float32), np.asarray(labels,np.int32)


def choose_mask(masks, scores, region, support, points, labels):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if (masks.ndim != 3 or masks.shape[1:] != region.shape or masks.dtype != np.bool_
            or scores.shape != (len(masks),) or not np.isfinite(scores).all()):
        raise ValueError('SAM2 分割输出格式无效')
    px, py = points.astype(int).T
    size = int(region.sum())
    ranked = []
    for i, m in enumerate(masks):
        if not m.any() or m.all() or (m & ~support).any():
            continue
        if not np.array_equal(m[py,px], labels.astype(bool)):
            continue
        overlap = int((m & region).sum())
        extra = int((m & ~region).sum())
        if overlap < .60*size or extra > .35*size:
            continue
        iou = overlap/(size+extra)
        ranked.append((iou, float(scores[i]), i))
    if not ranked:
        raise SegmentationRejected('SAM2 未找到符合语义边界和保护约束的候选区域')
    return masks[max(ranked)[2]]


def bounded_refine(rgb, proposal, predictor):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or proposal.dtype != np.bool_ or proposal.shape != rgb.shape[:2]
            or not proposal.any() or proposal.all()):
        raise ValueError('无效的 RGB 原图或语义选区')
    h,w=proposal.shape
    count, components, stats, _ = cv2.connectedComponentsWithStats(proposal.astype(np.uint8), connectivity=8)
    if count > 65:
        raise SegmentationRejected('定位区域过度碎片化，无法安全分割')
    result = np.zeros_like(proposal)
    try:
        for i in range(1,count):
            x,y,cw,ch,area = (int(v) for v in stats[i])
            if area < 4:
                raise SegmentationRejected('目标区域过小，无法可靠分割')
            pad=max(24, min(256, round(max(cw,ch)*.18)))
            sl=(slice(max(0,y-pad),min(h,y+ch+pad)),slice(max(0,x-pad),min(w,x+cw+pad)))
            local=components[sl]==i
            ph,pw=local.shape
            scale=min(1.,1024/max(ph,pw))
            sw,sh=max(1,round(pw*scale)),max(1,round(ph*scale))
            pixels=rgb[sl]
            small=local
            if scale<1:
                pixels=cv2.resize(pixels,(sw,sh),interpolation=cv2.INTER_AREA)
                small=cv2.resize(local.astype(np.float32),(sw,sh),interpolation=cv2.INTER_AREA)>0
            dist=cv2.distanceTransform(small.astype(np.uint8),cv2.DIST_L2,5)
            radius=max(2,min(16,round(float(dist.max())*.35)))
            support=cv2.dilate(small.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))).astype(bool)
            points,labels=prompts(small,support)
            yy,xx=np.nonzero(small)
            box=np.array([xx.min(),yy.min(),xx.max(),yy.max()],np.float32)
            predictor.set_image(pixels)
            masks,scores,_=predictor.predict(point_coords=points,point_labels=labels,box=box,multimask_output=True)
            chosen=choose_mask(masks,scores,small,support,points,labels)
            if scale<1:
                chosen=cv2.resize(chosen.astype(np.uint8),(pw,ph),interpolation=cv2.INTER_NEAREST)>0
            # Revalidate on source pixels: interpolation must not grow a thin region excessively.
            overlap=int((chosen & local).sum()); extra=int((chosen & ~local).sum())
            if overlap < .60*area or extra > .35*area:
                raise SegmentationRejected('SAM2 全分辨率映射超出语义范围')
            # A refinement must not join disjoint semantic components or cross
            # the original-pixel tolerance band after resampling.
            outside=cv2.distanceTransform((~local).astype(np.uint8),cv2.DIST_L2,5)
            if np.any(chosen & (outside>radius/scale+1)):
                raise SegmentationRejected('SAM2 全分辨率选区越过允许边界')
            neighbours=((components[sl]>0)&~local)|result[sl]
            if np.any(chosen & cv2.dilate(neighbours.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)):
                raise SegmentationRejected('SAM2 候选连接了独立目标，已拒绝')
            result[sl] |= chosen
    finally:
        predictor.reset_predictor()
    if result.sum()<4 or result.all():
        raise SegmentationRejected('SAM2 最终选区无效')
    return result
