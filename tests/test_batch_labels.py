from contextlib import closing
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS, validate_labels


def answer(primary='实验摄影'):
    return dict({k:'可见证据' for k in FIELDS},primary=primary,tags='纹理,逆光')


class LabelsTest(unittest.TestCase):
    def test_open_labels_and_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'; root.mkdir(); db=Path(tmp)/'db'
            Image.new('RGB',(900,400),'red').save(root/'a.png')
            Image.new('RGB',(400,900),'blue').save(root/'b.png')
            batch=ingest(root,db)['batch']
            def predict(im,q):
                self.assertEqual(max(im.size),768)
                return answer('抽象光影' if im.width>im.height else '微距实验')
            self.assertEqual(annotate(db,batch,predict,'v1')['annotated'],2)
            self.assertEqual(annotate(db,batch,predict,'v1')['existing'],2)
            self.assertEqual(annotate(db,batch,predict,'v2')['annotated'],2)
            with closing(sqlite3.connect(db)) as con, con:
                rows=con.execute('SELECT answer FROM predictions').fetchall()
                self.assertEqual(len(rows),4)
                self.assertEqual({json.loads(r[0])['primary'] for r in rows},{'抽象光影','微距实验'})
    def test_invalid_and_mutated_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'; root.mkdir(); db=Path(tmp)/'db'
            p=root/'a.png'; Image.new('RGB',(200,200),'red').save(p)
            batch=ingest(root,db)['batch']
            self.assertEqual(len(annotate(db,batch,lambda im,q: {},'v1')['errors']),1)
            Image.new('RGB',(200,200),'blue').save(p)
            self.assertEqual(len(annotate(db,batch,lambda im,q: answer(),'v1')['errors']),1)
            with closing(sqlite3.connect(db)) as con, con:
                self.assertEqual(con.execute('SELECT count(*) FROM predictions').fetchone()[0],0)
    def test_label_contract(self):
        self.assertEqual(validate_labels(answer())['primary'],'实验摄影')
        with self.assertRaises(ValueError): validate_labels(answer('人像，风光'))
