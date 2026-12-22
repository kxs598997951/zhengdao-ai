import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.scene_audit import fingerprint, DIMENSIONS
from zhengdao.scene_export import export


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'snapshot'; self.root.mkdir()
        self.out = self.root.parent/'out'
        self.hold = self.root.parent/'holdout.jsonl'
        rows = []
        for i, split in enumerate(('train', 'holdout')):
            im = Image.new('RGB', (128,128), (i*100,20,30))
            name = split+'.png'; folder = self.root if i==0 else self.hold.parent
            im.save(folder/name)
            rows.append(dict(split=split, group=split, task='scene', question='describe', reviewed=bool(i), images=[dict(path=name,label='original')], answer={k:'evidence' for k in DIMENSIONS}, source_digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()))
        self.row = rows[0]
        (self.root/'manifest.json').write_text(json.dumps(dict(photos=[dict(split=r['split'],group=r['group'],digest=r['source_digest']) for r in rows])))
        (self.root/'candidates.jsonl').write_text(json.dumps(rows[0]))
        self.hold.write_text(json.dumps(rows[1]))
        self.approvals = {fingerprint(self.row,(self.root/'train.png').read_bytes()):dict(approved=True,reviewer='human')}

    def test_export(self):
        self.assertEqual(export(self.root,self.out,self.approvals,self.hold),dict(train=1,holdout=1))
        rows = [json.loads(x) for x in (self.out/'dataset.jsonl').read_text().splitlines()]
        self.assertTrue(all(r['reviewed'] and (self.out/r['images'][0]['path']).is_file() for r in rows))

    def test_no_approval_or_changed_image(self):
        with self.assertRaises(ValueError): export(self.root,self.out,{},self.hold)
        Image.new('RGB',(128,128)).save(self.root/'train.png')
        with self.assertRaises(ValueError): export(self.root,self.out,self.approvals,self.hold)
        self.assertFalse(self.out.exists())

    def test_holdout_change(self):
        Image.new('RGB',(128,128)).save(self.hold.parent/'holdout.png')
        with self.assertRaises(ValueError): export(self.root,self.out,self.approvals,self.hold)
        self.assertFalse(self.out.exists())
