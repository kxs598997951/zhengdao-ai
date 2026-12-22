"""Open-vocabulary semantic region proposals; polygons are not pixel segmentation."""
import json
import cv2
import numpy as np

from .semantic_tasks import LOCATE, VERIFY, SYSTEM, CHECK


def polygon_mask(shape, encoded):
    h,w=shape
    if not isinstance(encoded,str) or len(encoded)>4096:
        raise ValueError("定位坐标无效。")
    try:
        polygons=json.loads(encoded)
    except (ValueError,TypeError) as exc:
        raise ValueError("定位坐标无法解析。") from exc
    if not isinstance(polygons,list) or not 1<=len(polygons)<=8:
        raise ValueError("定位区域数量无效。")
    mask=np.zeros((h,w),np.uint8)
    for poly in polygons:
        if not isinstance(poly,list) or not 3<=len(poly)<=40:
            raise ValueError("定位轮廓点数量无效。")
        points=[]
        for p in poly:
            if not isinstance(p,list) or len(p)!=2 or any(type(n) is not int or not 0<=n<=1000 for n in p):
                raise ValueError("定位坐标越界。")
            points.append([round(p[0]*(w-1)/1000),round(p[1]*(h-1)/1000)])
        contour=np.array(points,np.int32)
        if cv2.contourArea(contour)<1:
            raise ValueError("定位轮廓面积无效。")
        cv2.fillPoly(mask,[contour],1)
    count=cv2.countNonZero(mask)
    if count<4 or count==h*w:
        raise ValueError("局部生成选区无效：需要有效编辑区域及未编辑的场景上下文。")
    return mask.astype(bool)


def locate(worker, frame, instruction, predictor=None):
    from .quality import run_task, thumbnail, marked
    preview=thumbnail(frame.rgb)
    plan=run_task(worker,"locate",instruction,[("原图",preview)])
    if not plan["safe"] or plan["confidence"]<80:
        raise ValueError("无法可靠定位目标，请手动标记。")
    try:
        mask=polygon_mask(frame.rgb.shape[:2],plan["polygons"])
    except ValueError as exc:
        raise ValueError(f"{exc} 未修改原图。请用画笔涂满需要编辑的区域，再点“高质量编辑”。") from exc
    method = "vision_polygon_experimental"
    if predictor is not None:
        from .segmentation import refine
        mask = refine(frame.rgb, mask, predictor)
        method = "semantic_pixel_segmentation_experimental"
    review=run_task(worker,"verify_region",instruction,[("原图",preview),("自动选区",marked(frame.rgb,mask))])
    if not all(review[k] for k in ("correct","complete","protected")):
        raise ValueError("自动选区复核未通过："+review["reason"])
    return mask,{"proposal":plan,"review":review,"method":method,"coverage":float(mask.mean())}
