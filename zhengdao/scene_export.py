"""Publish explicitly reviewed scene training rows; never label holdout automatically."""
import json
import tempfile
from pathlib import Path
from .scene_audit import fingerprint


def export(root, output, approvals, holdout):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() or root == output or root in output.parents or output in root.parents:
        raise ValueError('需要独立新输出目录')
    holdout = Path(holdout).resolve(strict=True)
    frozen = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    allowed = {p['digest']: p['group'] for p in frozen['photos'] if p['split']=='train'}
    held = {p['digest']: p['group'] for p in frozen['photos'] if p['split']=='holdout'}
    if not allowed or not held or set(allowed)&set(held) or set(allowed.values())&set(held.values()):
        raise ValueError('划分冲突')
    output.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageOps
    import hashlib
    def digest(data):
        import io
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    from .scene_semantics import validate_scene
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'dataset'; (stage/'images').mkdir(parents=True)
        seen, seen_pixels, counts = set(), set(), dict(train=0, holdout=0)
        with (stage/'dataset.jsonl').open('w', encoding='utf-8') as stream:
            for split, folder, lines in [('train', root, root/'candidates.jsonl'), ('holdout', holdout.parent, holdout)]:
                for line in lines.read_text(encoding='utf-8').splitlines():
                    if not line.strip(): continue
                    row = json.loads(line)
                    if row['split'] != split or row['task'] != 'scene' or len(row['images']) != 1:
                        raise ValueError('无效场景样本')
                    source = row['source_digest']
                    if (allowed if split=='train' else held).get(source) != row['group']:
                        raise ValueError('样本不属于冻结划分')
                    path = (folder/row['images'][0]['path']).resolve(strict=True)
                    if folder not in path.parents: raise ValueError('路径越界')
                    data = path.read_bytes()
                    if split=='train':
                        approval = approvals.get(fingerprint(row, data), {})
                        if row.get('reviewed') is not False or approval.get('approved') is not True or not str(approval.get('reviewer','')).strip(): continue
                    elif row.get('reviewed') is not True or digest(data) != source:
                        raise ValueError('留出样本需要独立复核及原图指纹')
                    validate_scene(row['answer'])
                    pixel = digest(data)
                    if source in seen or pixel in seen_pixels: raise ValueError('重复样本')
                    seen.add(source); seen_pixels.add(pixel)
                    name = 'images/'+hashlib.sha256(data).hexdigest()+'.png'
                    # PIL reads by content, not extension; preserve original bytes.
                    (stage/name).write_bytes(data)
                    row['images'][0]['path'] = name
                    row['reviewed'] = True
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                    counts[split] += 1
        if not all(counts.values()) or not set(held).issubset(seen): raise ValueError('缺少训练样本或完整冻结留出集')
        if output.exists(): raise ValueError('禁止覆盖')
        stage.rename(output)
    return counts
