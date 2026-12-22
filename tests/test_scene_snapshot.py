import json
import tempfile
import unittest
from pathlib import Path
from zhengdao.scene_snapshot import manifest, load_previous


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'photos'
        self.previous = Path(tmp.name) / 'previous'
        self.previous.mkdir()
        self.data = manifest(self.root, 42, [dict(group='a', digest='a', split='train'),
                                             dict(group='b', digest='b', split='holdout')], ['b'])

    def save(self):
        (self.previous / 'manifest.json').write_text(json.dumps(self.data), encoding='utf-8')

    def test_roundtrip(self):
        self.save()
        self.assertEqual(load_previous(self.previous, self.root, 42), self.data)
        self.assertIsNone(load_previous(None, self.root, 42))

    def test_changed_root_or_seed(self):
        self.save()
        for root, seed in [(self.root, 43), (self.root / 'other', 42)]:
            with self.assertRaises(ValueError):
                load_previous(self.previous, root, seed)

    def test_conflict_and_missing_holdout(self):
        self.data['photos'][0]['digest'] = 'b'
        self.save()
        with self.assertRaises(ValueError):
            load_previous(self.previous, self.root, 42)
        self.data['photos'] = [dict(group='a', digest='a', split='train')]
        self.save()
        with self.assertRaises(ValueError):
            load_previous(self.previous, self.root, 42)
