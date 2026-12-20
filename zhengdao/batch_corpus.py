"""Versioned local photo corpus, stable session split and synthetic supervision."""
import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from .corpus import decode, EXTENSIONS


def digest(im):
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def signature(im):
    p = list(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum((p[y*9+x] > p[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))


def scan(root):
    photos, errors = [], []
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in EXTENSIONS:
            continue
        if root not in p.resolve().parents:
            continue
        rel = p.relative_to(root)
        try:
            im = decode(p)
            if min(im.size) < 128:
                raise ValueError('Image too small')
            photos.append(dict(path=rel.as_posix(), group=rel.parts[0] if len(rel.parts)>1 else '.',
                               digest=digest(im), dhash=signature(im)))
        except Exception as exc:
            errors.append(dict(path=rel.as_posix(), error=str(exc)))
    return photos, errors


def split_photos(photos, seed, previous):
    groups = sorted({p['group'] for p in photos}, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).digest())
    if previous is None:
        if len(groups) < 2:
            raise ValueError('至少需要两个独立拍摄场次目录，不能将同一场次随机拆分。')
        held = set(groups[:max(1, len(groups)//5)])
        frozen = None
    else:
        held = set(previous['holdout_groups'])
        frozen = {p['digest']: p['group'] for p in previous['photos'] if p['split']=='holdout'}
    # Give frozen evaluation photos first priority over copies in training folders.
    ordered = sorted(photos, key=lambda p: (p['group'] not in held, p['path']))
    keep, seen, skipped = [], set(), []
    for p in ordered:
        d, g = p['digest'], p['group']
        if g in held and frozen is not None and frozen.get(d) != g:
            skipped.append(dict(path=p['path'], reason='new_or_moved_holdout_photo'))
            continue
        if d in seen:
            skipped.append(dict(path=p['path'], reason='exact_duplicate'))
            continue
        seen.add(d)
        keep.append(dict(p, split='holdout' if g in held else 'train'))
    evals = [p for p in keep if p['split']=='holdout']
    if frozen is not None and {p['digest']:p['group'] for p in evals} != frozen:
        raise ValueError('冻结留出集缺失或变更，拒绝生成新的训练快照。')
    # Four 16-bit buckets: Hamming distance <= 3 must share at least one bucket.
    bands = {}
    for p in evals:
        h = p['dhash']
        for i in range(4):
            bands.setdefault((i, (h >> (16*i)) & 65535), set()).add(h)
    selected = []
    for p in keep:
        h = p['dhash']
        nearby = p['split']=='train' and any((h ^ other).bit_count() <= 3
            for i in range(4) for other in bands.get((i, (h >> (16*i)) & 65535), ()))
        if nearby:
            skipped.append(dict(path=p['path'], reason='near_duplicate_of_holdout'))
        else:
            selected.append(p)
    if not all(any(p['split']==s for p in selected) for s in ('train','holdout')):
        raise ValueError('清洗后训练集或留出集为空，请增加独立场次。')
    return selected, sorted(held), skipped


def write_samples(root, stage, p, side, variants, seed):
    im = decode(root / p['path'])
    if digest(im) != p['digest']:
        raise ValueError('导入期间原图发生变化：' + p['path'])
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    w, h = im.size
    for i in range(variants):
        rng = random.Random(f"{seed}:{p['digest']}:{i}")
        mask = Image.new('L', im.size)
        draw = ImageDraw.Draw(mask)
        mw, mh = max(1, int(w*rng.uniform(.12,.40))), max(1, int(h*rng.uniform(.12,.40)))
        x, y = rng.randrange(w-mw+1), rng.randrange(h-mh+1)
        shape = (x, y, x+mw-1, y+mh-1)
        (draw.ellipse if i%2==0 else draw.rectangle)(shape, fill=255)
        source = im.copy()
        source.paste((0,0,0), (0,0,w,h), mask)
        folder = stage / p['split'] / (p['digest'] + f'-{i:02d}')
        folder.mkdir(parents=True)
        im.save(folder/'target.png'); source.save(folder/'source.png'); mask.save(folder/'mask.png')
        record = dict(kind='synthetic_reconstruction', source_digest=p['digest'], group=p['group'],
                      instruction='根据周围场景修复缺失区域', selected=0,
                      attempts=[dict(prompt='Restore the missing area naturally, matching the surrounding scene.')])
        (folder/'edit.json').write_text(json.dumps(record,ensure_ascii=False),encoding='utf-8')


def prepare(root, output, side=768, variants=3, seed=42, previous=None):
    root, output = root.resolve(), output.resolve()
    if not root.is_dir() or output.exists() or root==output or root in output.parents or output in root.parents:
        raise ValueError('输入必须存在，输出须为独立的新目录。')
    if side not in (512,768,1024) or not 1 <= variants <= 16:
        raise ValueError('无效的训练分辨率或遮罩数量。')
    settings = dict(side=side, variants=variants, seed=seed)
    prior = json.loads((previous/'manifest.json').read_text(encoding='utf-8')) if previous else None
    if prior is not None and (prior.get('schema')!=1 or prior.get('settings')!=settings):
        raise ValueError('增量快照必须使用相同的配置及清单版本。')
    photos, errors = scan(root)
    selected, held, skipped = split_photos(photos, seed, prior)
    report = dict(train=sum(p['split']=='train' for p in selected)*variants,
                  holdout=sum(p['split']=='holdout' for p in selected)*variants,
                  photos=len(selected), skipped=skipped, errors=errors)
    manifest = dict(schema=1, settings=settings, holdout_groups=held, photos=selected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.corpus-') as tmp:
        stage = Path(tmp)/'snapshot'; stage.mkdir()
        for p in selected:
            write_samples(root, stage, p, side, variants, seed)
        for name, value in (('manifest',manifest),('report',report)):
            (stage/(name+'.json')).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        if output.exists():
            raise ValueError('禁止覆盖旧训练快照。')
        stage.rename(output)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--previous',type=Path)
    p.add_argument('--side',type=int,default=768)
    p.add_argument('--variants',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    print(json.dumps(prepare(a.input,a.output,a.side,a.variants,a.seed,a.previous),ensure_ascii=False))
