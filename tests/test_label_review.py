import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS
from zhengdao.label_review import listing, confirm, thumbnail


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)/'photos'; root.mkdir(); self.db=Path(self.tmp.name)/'db'
        for i,c in enumerate(('red','blue')): Image.new('RGB',(200,200),c).save(root/f'{i}.png')
        self.batch=ingest(root,self.db)['batch']
        annotate(self.db,self.batch,lambda im,q:dict({k:'可见证据' for k in FIELDS},primary='风光',tags='自然光'),'v1')
        self.rows=listing(self.db,self.batch,'v1')['items']

    def test_correction_and_scope(self):
        d=self.rows[0]['digest']
        self.assertTrue(thumbnail(self.db,d).startswith(b'\xff\xd8'))
        confirm(self.db,self.batch,'v1',[dict(digest=d,revision=0,fields=dict(primary='环境人像',tags='自然光'))])
        result=listing(self.db,self.batch,'v1',primary='环境人像')['items'][0]
        self.assertEqual(result['original']['primary'],'风光')
        self.assertEqual(result['answer']['primary'],'环境人像')
        self.assertEqual(result['fields'],['primary','tags'])
        self.assertEqual(listing(self.db,self.batch,'v1',pending=True)['total'],1)
        self.assertEqual(listing(self.db,self.batch,'v2')['total'],0)

    def test_atomic_batch_and_stale_revision(self):
        changes=[dict(digest=r['digest'],revision=0,fields=dict(primary='街拍')) for r in self.rows]
        with self.assertRaises(ValueError): confirm(self.db,self.batch,'v1',[changes[0],dict(changes[1],revision=9)])
        self.assertEqual([r['revision'] for r in listing(self.db,self.batch,'v1')['items']],[0,0])
        self.assertEqual(confirm(self.db,self.batch,'v1',changes),2)
        with self.assertRaises(ValueError): confirm(self.db,self.batch,'v1',changes)
        self.assertEqual(listing(self.db,self.batch,'v1',limit=1)['total'],2)
