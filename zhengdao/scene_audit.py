"""Independent candidate screening; never grants training approval."""
import hashlib
import json
from pathlib import Path

DIMENSIONS = ('visible_content', 'spatial_relations', 'materials', 'lighting', 'occlusion', 'uncertainty')


def fingerprint(row, image_bytes):
    payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload + b'\0' + hashlib.sha256(image_bytes).digest()).hexdigest()


def screen(root, row, reviewer, reviewer_id):
    if row.get('reviewed') is not False or row.get('split') != 'train' or row.get('task') != 'scene':
        raise ValueError('仅审核未复核的训练侧场景候选。')
    if not isinstance(reviewer_id, str) or not reviewer_id.strip() or reviewer_id == row.get('teacher_id'):
        raise ValueError('审核模型必须与教师模型不同。')
    answer = row['answer']
    if set(answer) != set(DIMENSIONS) or any(type(v) is not str or not v.strip() or len(v) > 512 for v in answer.values()):
        raise ValueError('无效场景标签。')
    root = Path(root).resolve()
    if len(row['images']) != 1:
        raise ValueError('场景候选必须包含一张图。')
    path = (root / row['images'][0]['path']).resolve(strict=True)
    if root not in path.parents or not path.is_file():
        raise ValueError('图像路径越界。')
    data = path.read_bytes()
    identity = fingerprint(row, data)
    # Pass a copy so a reviewer cannot mutate the candidate being audited.
    result = reviewer(data, json.loads(json.dumps(answer, ensure_ascii=False)))
    if not isinstance(result, dict) or set(result) != set(DIMENSIONS):
        raise ValueError('审核结果缺少维度。')
    for value in result.values():
        if not isinstance(value, dict) or set(value) != {'verdict', 'reason'} or value['verdict'] not in ('supported', 'uncertain', 'contradicted') or type(value['reason']) is not str or not value['reason'].strip():
            raise ValueError('无效审核结果。')
    verdicts = {v['verdict'] for v in result.values()}
    status = 'rejected' if 'contradicted' in verdicts else 'needs_review' if 'uncertain' in verdicts else 'screened'
    return dict(candidate_sha256=identity, reviewer_id=reviewer_id, dimensions=result,
                status=status, reviewed=False, approved_for_training=False)
