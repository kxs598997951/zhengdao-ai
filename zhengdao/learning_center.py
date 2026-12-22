"""Local learning center: reuse intake, annotation and field-scoped review."""
import sqlite3
from contextlib import closing
from pathlib import Path
from .intake import ingest
from .batch_labels import annotate_local
from .label_review import listing, confirm, thumbnail


class LearningCenter:
    def __init__(self, root, worker=None):
        self.database = Path(root)/'learning'/'photos.sqlite3'
        self.worker = worker

    def status(self):
        result = dict(batches=[], models=[], photos=0, annotation_available=self.worker is not None)
        if not self.database.exists():
            return result
        with closing(sqlite3.connect(self.database)) as db:
            result['photos'] = db.execute('SELECT count(*) FROM photos').fetchone()[0]
            result['batches'] = [dict(id=i, root=p) for i,p in db.execute('SELECT id,root FROM batches ORDER BY id DESC')]
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='predictions'").fetchone():
                result['models'] = [dict(batch=b, model_id=m, count=n) for b,m,n in db.execute('SELECT e.batch,p.model_id,count(DISTINCT p.digest) FROM predictions p JOIN entries e ON e.digest=p.digest GROUP BY e.batch,p.model_id')]
        return result

    def dispatch(self, action, req):
        if action == 'status':
            return self.status()
        if action == 'import':
            path = Path(req['folder']).expanduser()
            if not path.is_absolute():
                raise ValueError('请输入本机素材文件夹绝对路径')
            return ingest(path, self.database)
        if not self.database.is_file():
            raise ValueError('请先导入素材')
        batch = req['batch']
        if type(batch) is not int or batch < 1:
            raise ValueError('批次编号无效')
        if action == 'annotate':
            if self.worker is None:
                raise ValueError('未配置本地视觉标注模型')
            return annotate_local(self.database,batch,self.worker)
        if action == 'list':
            return listing(self.database,batch,req['model_id'],primary=req.get('primary'),pending=req.get('pending',False),offset=req.get('offset',0),limit=req.get('limit',24))
        if action == 'confirm':
            return {'confirmed':confirm(self.database,batch,req['model_id'],req['changes'])}
        raise ValueError('未知学习操作')

    def thumbnail(self, digest):
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or not self.database.is_file():
            raise ValueError('未知素材')
        return thumbnail(self.database,digest)
