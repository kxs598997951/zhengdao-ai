"""Build unreviewed scene supervision from the training side of a photo snapshot."""
import hashlib
import json
import tempfile
from pathlib import Path

from PIL import Image
from .scene_semantics import validate_scene

QUESTION = '分析原图可见内容、空间关系、材质、光影、遮挡及不确定性。'


def build(root, output, photos, teacher, decode, teacher_id, teacher_identity=None, snapshot_manifest=None, guard=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir() or output.exists() or root == output or root in output.parents or output in root.parents:
        raise ValueError('输入与新输出目录必须独立。')
    if not isinstance(teacher_id, str) or not teacher_id.strip():
        raise ValueError('必须记录教师模型标识。')
    owners, seen = {}, set()
    for p in photos:
        if p['split'] not in ('train', 'holdout') or not p['group']:
            raise ValueError('无效的数据划分。')
        if owners.setdefault(p['group'], p['split']) != p['split'] or p['digest'] in seen:
            raise ValueError('重复图像或分组泄漏。')
        seen.add(p['digest'])
    if set(owners.values()) != {'train', 'holdout'}:
        raise ValueError('需要独立训练与留出分组。')
    output.parent.mkdir(parents=True, exist_ok=True)
    errors, count = [], 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'snapshot'
        (stage / 'images').mkdir(parents=True)
        with (stage / 'candidates.jsonl').open('w', encoding='utf-8') as stream:
            for p in photos:
                if p['split'] != 'train':
                    continue
                if guard is not None:
                    guard.check()
                try:
                    source = (root / p['path']).resolve(strict=True)
                    if root not in source.parents:
                        raise ValueError('图像路径越界。')
                    im = decode(source).convert('RGB')
                    digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                    if digest != p['digest']:
                        raise ValueError('原图已变化。')
                    im.thumbnail((768, 768), Image.Resampling.LANCZOS)
                    answer = validate_scene(teacher(im, QUESTION))
                    name = 'images/' + digest + '.png'
                    im.save(stage / name)
                    row = dict(split='train', group=p['group'], task='scene', question=QUESTION,
                               images=[dict(path=name, label='原图')], answer=answer, reviewed=False,
                               source_digest=digest, teacher_id=teacher_id)
                    if teacher_identity is not None:
                        row['teacher_identity'] = teacher_identity
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    count += 1
                except Exception as exc:
                    errors.append(dict(path=p['path'], error=str(exc)))
        report = dict(candidates=count, holdout_skipped=sum(p['split']=='holdout' for p in photos),
                      errors=errors, reviewed=False, teacher_id=teacher_id)
        (stage / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        if snapshot_manifest is not None:
            (stage / 'manifest.json').write_text(json.dumps(snapshot_manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        if guard is not None:
            guard.check()
        if output.exists():
            raise ValueError('禁止覆盖旧快照。')
        stage.rename(output)
    return report


def prepare(root, output, worker, teacher_id, seed=42, previous=None):
    """Reuse the existing group/near-duplicate split and local vision runtime."""
    import numpy as np
    from .batch_corpus import scan, split_photos
    from .corpus import decode
    from .quality import run_task
    from .model_identity import vision_identity
    from .scene_snapshot import manifest, load_previous
    from .model_guard import ModelGuard
    guard = ModelGuard(worker)
    identity = vision_identity(worker)
    guard.check()
    root = Path(root).resolve()
    photos, scan_errors = scan(root)
    prior = load_previous(previous, root, seed)
    selected, held, skipped = split_photos(photos, seed, prior)
    snapshot = manifest(root, seed, selected, held)
    def teacher(im, question):
        return run_task(worker, 'scene', question, [('原图', np.asarray(im))])
    report = build(root, output, selected, teacher, decode, identity['id'], teacher_identity=identity, snapshot_manifest=snapshot, guard=guard)
    return dict(report, scan_errors=scan_errors, holdout_groups=held, skipped=skipped)
