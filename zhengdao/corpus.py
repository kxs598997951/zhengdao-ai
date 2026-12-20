"""Local photographic corpus preparation for supervised masked reconstruction.

Only user-authorized photos. Synthetic holes teach reconstruction, not real
object-removal intent. Keep independent evaluation photos outside this corpus.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp",
              ".dng", ".nef", ".cr2", ".cr3", ".arw", ".raf", ".rw2"}
RAW = {".dng", ".nef", ".cr2", ".cr3", ".arw", ".raf", ".rw2"}


def decode(path):
    if path.suffix.lower() in RAW:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            return Image.fromarray(raw.postprocess(use_camera_wb=True, output_bps=8))
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def prepare(root, output, side=768, seed=42):
    root, output = root.resolve(), output.resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Input and output must be separate directory trees.")
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    report = {"train": 0, "holdout": 0, "duplicates": 0, "errors": []}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        try:
            im = decode(p)
            digest = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if digest in seen:
                report["duplicates"] += 1
                continue
            seen.add(digest)
            rng = random.Random(int(digest[:16], 16)^seed)
            # Group by immediate source directory to reduce same-session leakage.
            group = str(p.parent.relative_to(root))
            group = group if group != "." else digest
            bucket = int(hashlib.sha256((str(seed)+group).encode()).hexdigest(),16)%10
            split = "holdout" if bucket == 0 else "train"
            if min(im.size) < 128:
                raise ValueError("Image too small")
            im.thumbnail((side,side), Image.Resampling.LANCZOS)
            w,h = im.size
            mask = Image.new("L",im.size)
            draw = ImageDraw.Draw(mask)
            x,y = rng.randrange(w//5, w*3//5),rng.randrange(h//5,h*3//5)
            dx,dy = max(1,w//4),max(1,h//4)
            if rng.random()<0.5:
                draw.ellipse((x,y,x+dx,y+dy),fill=255)
            else:
                draw.rectangle((x,y,x+dx,y+dy),fill=255)
            source = im.copy()
            source.paste((0,0,0),(0,0,w,h),mask)
            folder = output/split/digest
            folder.mkdir(parents=True)
            im.save(folder/"target.png")
            source.save(folder/"source.png")
            mask.save(folder/"mask.png")
            record = {"kind":"synthetic_reconstruction","source_digest":digest,
                      "group":group,"instruction":"根据周围场景修复缺失区域",
                      "selected":0,"attempts":[{"prompt":"Restore the missing area naturally, matching the surrounding scene."}]}
            (folder/"edit.json").write_text(json.dumps(record,ensure_ascii=False),encoding="utf-8")
            report[split]+=1
        except Exception as exc:
            report["errors"].append({"file":str(p.relative_to(root)),"error":str(exc)})
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--side",type=int,choices=(512,768,1024),default=768)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    print(json.dumps(prepare(a.input,a.output,a.side,a.seed),ensure_ascii=False))
