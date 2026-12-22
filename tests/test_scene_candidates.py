import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from zhengdao.scene_candidates import build
from zhengdao.scene_semantics import SCENE_FIELDS


class Candidates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'photos'
        self.root.mkdir()
        self.out = self.root.parent / 'output'
        self.photos = []
        for i, split in enumerate(('train', 'holdout')):
            im = Image.new('RGB', (900, 400), (i*100, 20, 30))
            name = str(i) + '.png'
            im.save(self.root / name)
            self.photos.append(dict(path=name, group=str(i), split=split,
                digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()))
        self.calls = []

    def teacher(self, im, question):
        self.calls.append(im.size)
        return {key: '观察证据' for key in SCENE_FIELDS}

    def run_build(self, teacher=None):
        return build(self.root, self.out, self.photos, teacher or self.teacher, Image.open, 'fixture')

    def test_only_train_unreviewed(self):
        report = self.run_build()
        self.assertEqual(self.calls, [(768, 341)])
        self.assertEqual(report['candidates'], 1)
        self.assertEqual(report['holdout_skipped'], 1)
        row = json.loads((self.out/'candidates.jsonl').read_text())
        self.assertFalse(row['reviewed'])
        self.assertEqual(row['teacher_id'], 'fixture')
        self.assertTrue((self.out/row['images'][0]['path']).is_file())
        with self.assertRaises(ValueError):
            self.run_build()

    def test_invalid_answer_and_changed_source(self):
        report = self.run_build(lambda *_: {})
        self.assertEqual(report['candidates'], 0)
        self.assertEqual(len(report['errors']), 1)
        self.out = self.root.parent/'second'
        Image.new('RGB', (900, 400)).save(self.root/'0.png')
        self.assertEqual(self.run_build()['candidates'], 0)
        self.assertEqual(self.calls, [])

    def test_group_leakage_rejected(self):
        self.photos[1]['group'] = self.photos[0]['group']
        with self.assertRaises(ValueError):
            self.run_build()
        self.assertFalse(self.out.exists())
