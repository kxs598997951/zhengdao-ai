import tempfile
import unittest
from pathlib import Path
from zhengdao.scene_audit import DIMENSIONS, screen


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'image.png').write_bytes(b'fixture')
        self.row = dict(reviewed=False, split='train', task='scene', teacher_id='teacher',
                        images=[dict(path='image.png')], answer={k: 'evidence' for k in DIMENSIONS})

    def run_screen(self, verdict='supported'):
        return screen(self.root, self.row, lambda *_: {k: dict(verdict=verdict, reason='evidence') for k in DIMENSIONS}, 'reviewer')

    def test_screen_never_approves(self):
        for verdict, status in [('supported', 'screened'), ('uncertain', 'needs_review'), ('contradicted', 'rejected')]:
            report = self.run_screen(verdict)
            self.assertEqual(report['status'], status)
            self.assertFalse(report['reviewed'])
            self.assertFalse(report['approved_for_training'])
        self.assertFalse(self.row['reviewed'])

    def test_fingerprint_binds_image_and_label(self):
        a = self.run_screen()['candidate_sha256']
        (self.root / 'image.png').write_bytes(b'changed')
        b = self.run_screen()['candidate_sha256']
        self.row['answer']['lighting'] = 'changed'
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, self.run_screen()['candidate_sha256'])

    def test_reject_same_teacher_and_invalid_review(self):
        with self.assertRaises(ValueError):
            screen(self.root, self.row, lambda *_: {}, 'teacher')
        with self.assertRaises(ValueError):
            screen(self.root, self.row, lambda *_: {}, 'reviewer')
        self.row['split'] = 'holdout'
        with self.assertRaises(ValueError):
            self.run_screen()
