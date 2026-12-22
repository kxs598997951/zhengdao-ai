"""Human feedback, field-scoped and versioned; no automatic training admission."""
import json
import sqlite3
from contextlib import contextmanager
from .photo_labels import FIELDS, validate_labels


@contextmanager
def connection(database):
    db = sqlite3.connect(database)
    db.row_factory = sqlite3.Row
    try:
        db.execute('''CREATE TABLE IF NOT EXISTS label_reviews (
            digest TEXT NOT NULL, model_id TEXT NOT NULL, revision INTEGER NOT NULL,
            original TEXT NOT NULL, answer TEXT NOT NULL, fields TEXT NOT NULL,
            PRIMARY KEY(digest,model_id,revision))''')
        yield db
    finally:
        db.close()


def latest(db, digest, model_id):
    return db.execute('SELECT * FROM label_reviews WHERE digest=? AND model_id=? ORDER BY revision DESC LIMIT 1', (digest,model_id)).fetchone()


def listing(database, batch, model_id, primary=None, pending=False, offset=0, limit=48):
    if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=100:
        raise ValueError('分页参数错误')
    with connection(database) as db:
        rows=db.execute('''SELECT DISTINCT p.digest,p.answer FROM predictions p JOIN entries e
            ON p.digest=e.digest WHERE e.batch=? AND p.model_id=? ORDER BY p.digest''',(batch,model_id))
        groups, items, total = {}, [], 0
        for row in rows:
            original=json.loads(row['answer']); old=latest(db,row['digest'],model_id)
            answer=json.loads(old['answer']) if old else original
            fields=json.loads(old['fields']) if old else []
            label=answer['primary']; groups[label]=groups.get(label,0)+1
            if (primary is not None and primary!=label) or (pending and old is not None and 'primary' in fields and 'tags' in fields):
                continue
            if offset<=total<offset+limit:
                items.append(dict(digest=row['digest'],original=original,answer=answer,fields=fields,revision=old['revision'] if old else 0))
            total+=1
        return dict(groups=groups,total=total,items=items)


def thumbnail(database,digest):
    with connection(database) as db:
        row=db.execute('SELECT thumbnail FROM photos WHERE digest=?',(digest,)).fetchone()
        if row is None: raise ValueError('未知素材')
        return row['thumbnail']


def confirm(database,batch,model_id,changes):
    """Each change: digest, expected revision, explicitly checked field/value map."""
    if not isinstance(changes,list) or not 1<=len(changes)<=500:
        raise ValueError('审核批量范围错误')
    with connection(database) as db, db:
        db.execute('BEGIN IMMEDIATE')
        seen=set()
        for item in changes:
            digest=item['digest']; patch=item['fields']; revision=item['revision']
            if digest in seen or type(revision) is not int or not isinstance(patch,dict) or not patch or not patch.keys()<=FIELDS.keys():
                raise ValueError('审核字段错误或重复')
            seen.add(digest)
            row=db.execute('''SELECT p.answer FROM predictions p WHERE p.digest=? AND p.model_id=?
                AND EXISTS(SELECT 1 FROM entries e WHERE e.batch=? AND e.digest=p.digest)''',(digest,model_id,batch)).fetchone()
            if row is None: raise ValueError('不存在本批次模型预测')
            old=latest(db,digest,model_id)
            if revision!=(old['revision'] if old else 0): raise ValueError('审核版本冲突，请刷新')
            original=row['answer']; answer=json.loads(old['answer'] if old else original)
            fields=set(json.loads(old['fields']) if old else [])
            answer.update(patch); validate_labels(answer)
            if 'primary' in patch and answer['primary'].strip()=='待确认': raise ValueError('请先确定主要题材')
            fields.update(patch)
            db.execute('INSERT INTO label_reviews VALUES (?,?,?,?,?,?)',(digest,model_id,revision+1,original,json.dumps(answer,ensure_ascii=False),json.dumps(sorted(fields))))
        return len(seen)
