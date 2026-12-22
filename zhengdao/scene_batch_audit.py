"""Resumable scene screening. Cached reports never authorize training."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .scene_audit import DIMENSIONS, fingerprint, screen

POLICY = 'scene-screen-v1'


def batch(root, database, reviewer, reviewer_id, guard=None, validate_row=None):
    root = Path(root).resolve(strict=True)
    database = Path(database).resolve()
    if database == root or root in database.parents:
        raise ValueError('审核数据库必须独立于候选快照。')
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError('缺少审核者身份。')
    database.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(screened=0, needs_review=0, rejected=0, errors=0, reused=0)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS audits (candidate TEXT, reviewer TEXT, policy TEXT, report TEXT, PRIMARY KEY(candidate, reviewer, policy))')
        db.execute('CREATE TABLE IF NOT EXISTS failures (line INTEGER, snapshot TEXT, reviewer TEXT, error TEXT, PRIMARY KEY(line, snapshot, reviewer))')
        with (root / 'candidates.jsonl').open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                if guard is not None:
                    guard.check()
                try:
                    row = json.loads(line)
                    if row.get('reviewed') is not False or row.get('split') != 'train' or row.get('task') != 'scene' or row.get('teacher_id') == reviewer_id:
                        raise ValueError('无效候选或教师自审。')
                    if validate_row is not None:
                        validate_row(row)
                    if len(row['images']) != 1:
                        raise ValueError('需要一张候选图。')
                    path = (root / row['images'][0]['path']).resolve(strict=True)
                    if root not in path.parents:
                        raise ValueError('图像路径越界。')
                    key = fingerprint(row, path.read_bytes())
                    cached = db.execute('SELECT report FROM audits WHERE candidate=? AND reviewer=? AND policy=?', (key, reviewer_id, POLICY)).fetchone()
                    if cached:
                        report = json.loads(cached[0])
                        if report.get('candidate_sha256') != key or report.get('reviewer_id') != reviewer_id or report.get('approved_for_training') is not False or report.get('reviewed') is not False or report.get('status') not in ('screened', 'needs_review', 'rejected'):
                            raise ValueError('审核缓存无效。')
                        counts['reused'] += 1
                    else:
                        report = screen(root, row, reviewer, reviewer_id)
                        if report['candidate_sha256'] != key or fingerprint(row, path.read_bytes()) != key:
                            raise ValueError('审核期间候选发生变化。')
                        if guard is not None:
                            guard.check()
                        db.execute('INSERT INTO audits VALUES (?, ?, ?, ?)', (key, reviewer_id, POLICY, json.dumps(report, ensure_ascii=False)))
                    db.execute('DELETE FROM failures WHERE line=? AND snapshot=? AND reviewer=?', (number, str(root), reviewer_id))
                    db.commit()
                    counts[report['status']] += 1
                except Exception as exc:
                    db.rollback()
                    if guard is not None:
                        guard.check()
                    db.execute('INSERT OR REPLACE INTO failures VALUES (?, ?, ?, ?)', (number, str(root), reviewer_id, str(exc)))
                    db.commit()
                    counts['errors'] += 1
    return counts


def batch_local(root, database, worker):
    from .model_identity import vision_identity, require_distinct
    from .model_guard import ModelGuard
    from .scene_audit import local_reviewer
    guard = ModelGuard(worker)
    identity = vision_identity(worker)
    guard.check()
    def validate_row(row):
        teacher = row.get('teacher_identity')
        if not isinstance(teacher, dict) or teacher.get('id') != row.get('teacher_id'):
            raise ValueError('候选缺少教师权重指纹。')
        require_distinct(teacher, identity)
    return batch(root, database, local_reviewer(worker), identity['id'], guard, validate_row)
