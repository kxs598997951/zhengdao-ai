import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.photo_labels import FIELDS
from zhengdao.label_review import listing, confirm
from zhengdao.feedback_export import export


class ExportTest(unittest.TestCase):
    def test_only_checked_fields_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'; root.mkdir(); db=Path(tmp)/'db'
            for i in range(2):
                im=Image.new('RGB',(200,200),'white'); d=ImageDraw.Draw(im)
                for x in range(0,200,20):
                    d.rectangle((x,0,x+9,199),fill=(x if i else 199-x,)*3)
                im.save(root/f'{i}.png')
            batch=ingest(root,db)['batch']
            annotate(db,batch,lambda im,q:dict({k:'证据' for k in FIELDS},primary='风光',tags='自然光'),'v1')
            rows=listing(db,batch,'v1')['items']
            confirm(db,batch,'v1',[dict(digest=r['digest'],revision=0,fields={'primary':'街拍'}) for r in rows])
            assignments={r['digest']:dict(group=str(i),split=('train','holdout')[i]) for i,r in enumerate(rows)}
            out=Path(tmp)/'out'
            self.assertEqual(export(db,out,'v1',assignments),dict(train=1,holdout=1))
            data=[json.loads(x) for x in (out/'dataset.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['answer']=={'primary':'街拍'} and r['task']=='photo_field_primary' for r in data))
            with self.assertRaises(ValueError): export(db,out,'v1',assignments)
            for a in assignments.values(): a['group']='same'
            with self.assertRaises(ValueError): export(db,Path(tmp)/'bad','v1',assignments)
