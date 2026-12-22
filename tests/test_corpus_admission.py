import json, random, tempfile, unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.label_review import listing, confirm
from zhengdao.photo_labels import FIELDS
from zhengdao.learning_corpus import prepare
class Admission(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name); self.photos=self.root/'photos'; self.photos.mkdir(); self.db=self.root/'db'
        for i in range(6):
            Image.frombytes('RGB',(200,200),random.Random(i).randbytes(120000)).save(self.photos/f'{i}.png')
        self.batch=ingest(self.photos,self.db)['batch']
        annotate(self.db,self.batch,lambda im,q:dict({k:'证据' for k in FIELDS},primary='风光',tags=''),'v1')
        self.rows=listing(self.db,self.batch,'v1')['items']; self.review(self.rows[:3],{'primary':'风光'})
        self.a=self.root/'a'; prepare(self.db,self.a,variants=1)
        self.meta=json.loads((self.a/'manifest.json').read_text())
    def review(self,rows,fields):
        confirm(self.db,self.batch,'v1',[dict(digest=r['digest'],revision=r['revision'],fields=fields) for r in rows])
    def test_unreviewed_reconstruction_only(self):
        self.assertEqual(len(self.meta['photos']),6)
        rows=[json.loads(s) for s in (self.a/'vision/dataset.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),3)
        for d,p in self.meta['photos'].items():
            self.assertTrue((self.a/'generation'/p['split']/(d+'-00')/'target.png').exists())
            if not p['labels']: self.assertEqual(p['split'],'train'); self.assertNotIn(d,{r['source_digest'] for r in rows})
    def test_new_feedback_append(self):
        d=next(d for d,p in self.meta['photos'].items() if p['split']=='train' and p['labels'])
        self.review([r for r in listing(self.db,self.batch,'v1')['items'] if r['digest']==d],{'tags':'山水'})
        b=self.root/'b'; self.assertEqual(prepare(self.db,b,self.a,variants=1)['new_reviewed_fields'],1)
        self.assertTrue((b/'vision/dataset.jsonl').read_bytes().startswith((self.a/'vision/dataset.jsonl').read_bytes()))
    def test_conflict_blocks(self):
        d=next(d for d,p in self.meta['photos'].items() if p['split']=='train' and p['labels'])
        self.review([r for r in listing(self.db,self.batch,'v1')['items'] if r['digest']==d],{'primary':'人像'})
        b=self.root/'b'
        with self.assertRaisesRegex(ValueError,'新视觉训练谱系'): prepare(self.db,b,self.a,variants=1)
        self.assertFalse(b.exists())
