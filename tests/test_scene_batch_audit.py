import json
import tempfile
import unittest
from pathlib import Path
from zhengdao.scene_audit import DIMENSIONS
from zhengdao.scene_batch_audit import batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'snapshot'
        self.root.mkdir()
        self.db = self.root.parent / 'audit.sqlite'
        self.rows = []
        for i in range(3):
            name = str(i) + '.png'
            (self.root / name).write_bytes(bytes([i]))
            self.rows.append(dict(split='train', task='scene', reviewed=False, teacher_id='teacher', images=[dict(path=name)], answer={k:'evidence' for k in DIMENSIONS}))
        (self.root / 'candidates.jsonl').write_text('\n'.join(map(json.dumps, self.rows)))
        self.calls = []

    def reviewer(self, data, answer):
        self.calls.append(data)
        return {k:dict(verdict='supported', reason='evidence') for k in DIMENSIONS}

    def test_resume_after_interrupt(self):
        def interrupted(data, answer):
            if data == b'\x01':
                raise KeyboardInterrupt()
            return self.reviewer(data, answer)
        with self.assertRaises(KeyboardInterrupt):
            batch(self.root, self.db, interrupted, 'reviewer')
        report = batch(self.root, self.db, self.reviewer, 'reviewer')
        self.assertEqual(report['reused'], 1)
        self.assertEqual(report['screened'], 3)
        self.assertEqual(len(self.calls), 3)

    def test_changed_image_invalidates_cache(self):
        batch(self.root, self.db, self.reviewer, 'reviewer')
        (self.root / '0.png').write_bytes(b'changed')
        self.assertEqual(batch(self.root, self.db, self.reviewer, 'reviewer')['reused'], 2)
        self.assertEqual(len(self.calls), 4)

    def test_errors_retry_and_self_review_rejected(self):
        self.assertEqual(batch(self.root, self.db, lambda *_: {}, 'reviewer')['errors'], 3)
        self.assertEqual(batch(self.root, self.db, self.reviewer, 'reviewer')['screened'], 3)
        self.assertEqual(batch(self.root, self.db, self.reviewer, 'teacher')['errors'], 3)
