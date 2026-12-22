"""Decoded RGB pixels outside the authorized mask are owned by the source."""
from __future__ import annotations

import io
import os
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

MAX_PIXELS = 45_000_000
MAX_SIDE = 16384
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def check_size(w, h):
    if not 0 < w <= MAX_SIDE or not 0 < h <= MAX_SIDE or w*h > MAX_PIXELS:
        raise ValueError("不支持这个尺寸：每边最多 16384，合计最多 4500 万像素。")


@dataclass
class Frame:
    rgb: np.ndarray
    icc: bytes | None = None


def load_image(raw: bytes) -> Frame:
    return load_image_file(io.BytesIO(raw))


def load_image_file(source) -> Frame:
    """Read a local path or file object directly, without base64 or a compressed byte copy."""
    if isinstance(source, (str, os.PathLike)):
        from .raw_input import RAW_SUFFIXES, decode_raw
        if Path(source).suffix.lower() in RAW_SUFFIXES:
            return decode_raw(source)
    with Image.open(source) as image:
        check_size(*image.size)
        if image.format not in {"JPEG", "PNG", "WEBP", "TIFF"} or getattr(image, "n_frames", 1) != 1:
            raise ValueError("仅支持单帧 JPEG、PNG、WebP、TIFF。")
        if image.mode not in {"RGB", "L", "P", "CMYK", "RGBA", "LA"}:
            raise ValueError("V0.1 仅支持常规 8 位图像，不处理 RAW、HDR 或 16 位图。")
        if "transparency" in image.info or ("A" in image.getbands() and image.getchannel("A").getextrema()[0] < 255):
            raise ValueError("V0.1 不处理透明原图，请先在编辑器中铺底。")
        image = ImageOps.exif_transpose(image)
        icc = image.info.get("icc_profile")
        if image.mode != "RGB" and icc and image.mode in {"L", "CMYK"}:
            try:
                image = ImageCms.profileToProfile(image, ImageCms.getOpenProfile(io.BytesIO(icc)), SRGB, outputMode="RGB")
                icc = SRGB.tobytes()
            except (OSError, ImageCms.PyCMSError) as exc:
                raise ValueError("无法读取原图色彩配置，请先转为 RGB。") from exc
        elif image.mode == "CMYK":
            raise ValueError("CMYK 原图缺少色彩配置，请先转为 RGB。")
        elif image.mode in {"L","LA"}:
            icc = None
        return Frame(np.array(image if image.mode == "RGB" else image.convert("RGB"), copy=True), icc)


def png(rgb, icc=None):
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG", compress_level=3, icc_profile=icc)
    return out.getvalue()


def encode(frame: Frame, kind: str):
    if kind == "png":
        return png(frame.rgb, frame.icc)
    if kind == "jpg":
        out = io.BytesIO()
        Image.fromarray(frame.rgb).save(out, format="JPEG", quality=100, subsampling=0, icc_profile=frame.icc)
        return out.getvalue()
    raise ValueError("输出格式须为 png 或 jpg。")


def load_mask(raw, size, *, resize=False):
    with Image.open(io.BytesIO(raw)) as im:
        check_size(*im.size)
        if im.format != "PNG":
            raise ValueError("遮罩须为 PNG；白色编辑，黑色保护。")
        if im.size != size and not resize:
            raise ValueError("遮罩与原图尺寸不一致。")
        im = im.convert("L")
        if im.size != size:
            im = im.resize(size, Image.Resampling.NEAREST)
        return np.asarray(im) >= 128


def checked_mask(mask, shape):
    if mask is None or mask.shape != shape or not np.any(mask):
        raise ValueError("请先标出要编辑的区域。")
    return mask.astype(bool, copy=False)


def bounds(mask, margin):
    by = np.flatnonzero(mask.any(axis=1)); bx = np.flatnonzero(mask.any(axis=0))
    return (slice(max(0, by[0]-margin), min(mask.shape[0], by[-1]+1+margin)),
            slice(max(0, bx[0]-margin), min(mask.shape[1], bx[-1]+1+margin)))


def color_anchor(original, proposal, mask):
    """A bounded RGB offset fitted only on the context ring, not on the deleted object."""
    ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19,19))).astype(bool) & ~mask
    if np.count_nonzero(ring) < 32:
        return proposal
    a = original[ring][::max(1, np.count_nonzero(ring)//40_000)].astype(np.int16)
    b = proposal[ring][::max(1, np.count_nonzero(ring)//40_000)].astype(np.int16)
    offset = np.clip(np.median(a-b, axis=0), -16, 16)
    adjusted = proposal.copy()
    adjusted[mask] = np.rint(np.clip(adjusted[mask].astype(np.float32)+offset, 0, 255)).astype(np.uint8)
    return adjusted


def compose(base, candidate, mask, *, feather=0, match=False):
    if candidate.shape != base.shape or mask.shape != base.shape[:2] or candidate.dtype != np.uint8:
        raise ValueError("候选图与原图尺寸或颜色格式不匹配。")
    result = base.copy()
    if match:
        candidate = color_anchor(base, candidate, mask)
    if feather:
        layer = np.pad(mask.astype(np.uint8), 1)
        dist = cv2.distanceTransform(layer, cv2.DIST_L2, 3)[1:-1,1:-1]
        weight = np.minimum(dist[mask]/float(feather), 1).astype(np.float32)[:,None]
        result[mask] = np.rint(candidate[mask]*weight+base[mask]*(1-weight)).astype(np.uint8)
    else:
        result[mask] = candidate[mask]
    return result


def select_box(frame, box):
    """Rectangular GrabCut, explicit user rectangle, not semantic segmentation."""
    rgb = frame.rgb; h,w=rgb.shape[:2]
    if len(box) != 4 or not all(type(v) is int for v in box):
        raise ValueError("选区必须是四个整数。")
    xa,ya,xb,yb=box
    if not (0 <= xa < xb <= w and 0 <= ya < yb <= h and min(xb-xa,yb-ya)>=5 and (xb-xa)*(yb-ya)<w*h):
        raise ValueError("请框住目标，给图片保留一圈背景。")
    scale=min(1.0,1200/max(h,w))
    sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
    image=cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA) if scale<1 else rgb
    x0,y0=round(xa*sw/w),round(ya*sh/h)
    x1,y1=min(sw,round(xb*sw/w)),min(sh,round(yb*sh/h))
    if min(x1-x0,y1-y0)<3 or ((x1-x0)*(y1-y0)>=sw*sh):
        raise ValueError("选区太小或缺少背景，请重新框选。")
    mask=np.zeros((sh,sw),np.uint8); back=np.zeros((1,65),np.float64); fore=back.copy()
    cv2.grabCut(image,mask,(x0,y0,x1-x0,y1-y0),back,fore,4,cv2.GC_INIT_WITH_RECT)
    mask=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    if (sw,sh)!=(w,h):
        mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    authorized=np.zeros((h,w),bool); authorized[ya:yb,xa:xb]=True
    result=(mask>0) & authorized
    if not result.any():
        raise ValueError("未分出可靠前景，可以收紧选框或改用画笔。")
    return result


def expand(frame, padding):
    if len(padding)!=4 or not all(type(v) is int and 0<=v<=4096 for v in padding) or not any(padding):
        raise ValueError("上下左右至少一边大于 0，每边最多 4096 像素。")
    l,t,r,b=padding; h,w=frame.rgb.shape[:2]
    check_size(w+l+r,h+t+b)
    extended=cv2.copyMakeBorder(frame.rgb,t,b,l,r,cv2.BORDER_REPLICATE)
    editable=np.ones(extended.shape[:2],bool); editable[t:t+h,l:l+w]=False
    return Frame(extended,frame.icc),editable


def perform(frame, mode, mask=None, *, offset=None, padding=None, feather=0, match=False, backend=None, prompt=""):
    if type(feather) is not int or not 0<=feather<=48:
        raise ValueError("内侧羽化须为 0–48 像素。")
    if mode in {"extend-edge","outpaint"}:
        frame,mask=expand(frame,padding or [])
        if mode=="extend-edge":
            return frame
    rgb=frame.rgb
    mask=checked_mask(mask,rgb.shape[:2])
    if mode=="clone":
        if not offset or len(offset)!=2 or not all(type(v) is int for v in offset):
            raise ValueError("请先选择取样点和落点。")
        d_x,d_y=offset
        ys,xs=np.nonzero(mask); sy,sx=ys+d_y,xs+d_x
        if sy.min()<0 or sy.max()>=rgb.shape[0] or sx.min()<0 or sx.max()>=rgb.shape[1]:
            raise ValueError("部分取样超出原图边界，请调整取样点或遮罩。")
        sl=bounds(mask,0)
        candidate=rgb[sl].copy()
        candidate[mask[sl]]=rgb[sy,sx]
    elif mode=="remove":
        sl=bounds(mask,48)
        if mask[sl].all():
            raise ValueError("遮罩没有保留背景，无法进行修复。")
        candidate=cv2.inpaint(rgb[sl].copy(),mask[sl].astype(np.uint8)*255,4,cv2.INPAINT_TELEA)
    elif mode in {"fill","outpaint","lama"}:
        if backend is None:
            raise ValueError("尚未配置这个模式的推理引擎。")
        sl=(slice(None),slice(None)) if mode=="outpaint" else bounds(mask,128)
        candidate=backend.generate(rgb[sl],mask[sl],prompt)
    else:
        raise ValueError("不支持这个编辑模式。")
    result=rgb.copy()
    result[sl]=compose(rgb[sl],candidate,mask[sl],feather=feather,match=match and mode in {"fill","lama","outpaint"})
    return Frame(result,frame.icc)


def interpret(text):
    """Predictable Chinese command routing; never turns prose into a larger mask."""
    text=text.strip()
    if not text or len(text)>1000:
        raise ValueError("请输入 1–1000 字的修图指令。")
    protect=any(w in text for w in ("不动","保留","保护","保持","不改"))
    rules=((("扩图","扩展","画布","扩展画面"),"outpaint"),
           (("仿制","图章","取样"),"clone"),
           (("填充","补上","替换","加上","生成"),"fill"),
           (("消除","去除","移除","擦掉","去掉","抹掉","修复"),"lama"))
    # Do not silently choose when the sentence explicitly asks for different actions.
    lead=text
    for fence in ("，不要","，不动","，保留","，保护","，保持","，不改","。不要","；不要"):
        lead=lead.split(fence,1)[0]
    hits=[mode for words,mode in rules if any(w in lead for w in words)]
    mode=hits[0] if len(hits)==1 else None
    return {"mode":mode,"prompt":text,"protect":protect,"requires_review":True}
