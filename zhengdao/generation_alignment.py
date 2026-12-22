"""Aligned resampling with conservative mask coverage and no hidden-pixel leakage."""
import cv2
import numpy as np


def aligned_crop(source, target, mask, side):
    import torch
    if source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3 or mask.shape != source.shape[:2]:
        raise ValueError('图像与遮罩尺寸不一致')
    mask = mask.astype(bool)
    if not mask.any() or mask.all() or not np.array_equal(source[~mask], target[~mask]):
        raise ValueError('遮罩或受保护像素不一致')
    by, bx = np.where(mask)
    margin = max(160, min(mask.shape)//10)
    region = (slice(max(0,by.min()-margin),by.max()+1+margin), slice(max(0,bx.min()-margin),bx.max()+1+margin))
    h,w = mask[region].shape
    scale = side/max(h,w)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    x,y = (side-nw)//2,(side-nh)//2
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    def resize(a):
        a = cv2.resize(a[region],(nw,nh),interpolation=interpolation)
        return cv2.copyMakeBorder(a,y,side-nh-y,x,side-nw-x,cv2.BORDER_REFLECT_101)
    matte = resize(mask.astype(np.float32)) > 0
    if not matte.any() or matte.all():
        raise ValueError('缩放后无有效编辑区域或上下文')
    def rgb(a):
        return torch.from_numpy(resize(a)).permute(2,0,1)[None].float()/127.5-1
    m = torch.from_numpy(matte)[None,None].float()
    return rgb(target), rgb(source)*(1-m), m
