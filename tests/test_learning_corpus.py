import json
import random
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.label_review import listing, confirm
from zhengdao.photo_labels import FIELDS
from zhengdao.learning_corpus import prepare, files


class LearningCorpusTest(unittest.TestCase):
    def test_incremental_and_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'; root.mkdir(); db=Path(tmp)/'db'
            def add(i):
                rng=random.Random(i)
                im=Image.frombytes('RGB',(200,200),rng.randbytes(120000))
                im.save(root/f'{i}.png')
            def review():
                b=ingest(root,db)['batch']
                annotate(db,b,lambda im,q:dict({k:'证据' for k in FIELDS},primary='风光',tags=''),'v1')
                rows=listing(db,b,'v1')['items']
                confirm(db,b,'v1',[dict(digest=r['digest'],revision=0,fields={'primary':'风光'}) for r in rows if not r['revision']])
            for i in range(5): add(i)
            review(); a=Path(tmp)/'a'; b=Path(tmp)/'b'
            self.assertEqual(prepare(db,a,variants=1)['photos'],5)
            old=json.loads((a/'manifest.json').read_text())
            add(6); review()
            self.assertEqual(prepare(db,b,a,variants=1)['added'],1)
            new=json.loads((b/'manifest.json').read_text())
            self.assertEqual({k:v for k,v in new['photos'].items() if v['split']=='holdout'},{k:v for k,v in old['photos'].items() if v['split']=='holdout'})
            for p,h in old['files'].items():
                if p!='vision/dataset.jsonl': self.assertEqual(new['files'][p],h)
            self.assertTrue((b/'vision/dataset.jsonl').read_bytes().startswith((a/'vision/dataset.jsonl').read_bytes()))
            (a/'vision/dataset.jsonl').write_text('bad')
            with self.assertRaises(ValueError): prepare(db,Path(tmp)/'c',a,variants=1)
