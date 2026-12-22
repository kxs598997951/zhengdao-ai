import hashlib, json, random, tempfile, unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.photo_labels import FIELDS
from zhengdao.label_audit import screen
from zhengdao.learning_corpus import prepare


def identity(n):
    m=bytes([n])*32; p=bytes([9])*32
    return dict(model_sha256=m.hex(),projection_sha256=p.hex(),id=hashlib.sha256(m+p).hexdigest())


class AutoAudit(unittest.TestCase):
    def test_without_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); photos=root/'photos'; photos.mkdir(); db=root/'db'
            for i in range(5):
                Image.frombytes('RGB',(200,200),random.Random(i).randbytes(120000)).save(photos/f'{i}.png')
            ingest(photos,db)
            answer=dict({k:'证据' for k in FIELDS},primary='风光',tags='')
            def judge(im,a): return {k:dict(verdict='supported' if k=='primary' else 'uncertain',reason='可见依据') for k in FIELDS}
            def audit(db,im,d): return screen(im,d,answer,identity(1),identity(2),judge)
            out=root/'out'; prepare(db,out,variants=1,auditor=audit)
            rows=[json.loads(l) for l in (out/'vision/dataset.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),5)
            self.assertEqual({r['split'] for r in rows},{'train','holdout'})
            self.assertTrue(all(r['answer']=={'primary':'风光'} and r['automatic_review']['verdict']=='supported' for r in rows))
            with self.assertRaises(ValueError): screen(None,'x',answer,identity(1),identity(1),judge)
