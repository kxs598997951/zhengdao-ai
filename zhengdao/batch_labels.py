"""Sequential annotation of imported photos; predictions are never approvals."""
import hashlib
import json
import sqlite3
from pathlib import Path
from PIL import Image
from .corpus import decode
from .photo_labels import QUESTION, validate_labels


def annotate(database, batch, predict, model_id, guard=lambda: None):
    if not isinstance(model_id,str) or not model_id.strip():
        raise ValueError('缺少模型标识')
    db = sqlite3.connect(database)
    try:
        if not db.execute('SELECT 1 FROM batches WHERE id=?',(batch,)).fetchone():
            raise ValueError('未知素材批次')
        db.execute('''CREATE TABLE IF NOT EXISTS predictions (
            digest TEXT NOT NULL, model_id TEXT NOT NULL, answer TEXT NOT NULL,
            PRIMARY KEY(digest,model_id))''')
        rows = db.execute('''SELECT DISTINCT p.digest,p.source FROM photos p
            JOIN entries e ON p.digest=e.digest WHERE e.batch=? AND e.status IN ('added','duplicate')
            ORDER BY p.digest''',(batch,)).fetchall()
        report = dict(annotated=0, existing=0, errors=[])
        for digest, source in rows:
            guard()
            if db.execute('SELECT 1 FROM predictions WHERE digest=? AND model_id=?',(digest,model_id)).fetchone():
                report['existing']+=1
                continue
            try:
                with decode(Path(source)) as im:
                    if hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()!=digest:
                        raise ValueError('原图已变化')
                    im.thumbnail((768,768),Image.Resampling.LANCZOS)
                    answer=validate_labels(predict(im,QUESTION))
            except Exception as exc:
                report['errors'].append(dict(digest=digest,error=str(exc)))
                continue
            guard()
            with db:
                db.execute('INSERT INTO predictions VALUES (?,?,?)',(digest,model_id,json.dumps(answer,ensure_ascii=False)))
            report['annotated']+=1
        return report
    finally:
        db.close()


def annotate_local(database,batch,worker):
    import numpy as np
    from .quality import run_task
    from .model_guard import ModelGuard
    from .model_identity import vision_identity
    guard=ModelGuard(worker)
    identity=vision_identity(worker)
    guard.check()
    return annotate(database,batch,lambda im,q:run_task(worker,'photo_labels',q,[('原图',np.asarray(im))]),identity['id'],guard.check)
