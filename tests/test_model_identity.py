import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zhengdao.model_identity import vision_identity, require_distinct


class IdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def worker(self, name, model, projection):
        m, p = self.root / (name + '.gguf'), self.root / (name + '.proj')
        m.write_bytes(model)
        p.write_bytes(projection)
        return SimpleNamespace(model=m, mmproj=p)

    def test_renaming_does_not_change_identity(self):
        a = vision_identity(self.worker('a', b'model', b'projection'))
        b = vision_identity(self.worker('b', b'model', b'projection'))
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            require_distinct(a, b)

    def test_projection_change_does_not_make_teacher_independent(self):
        a = vision_identity(self.worker('a', b'model', b'projection'))
        b = vision_identity(self.worker('b', b'model', b'other'))
        self.assertNotEqual(a['id'], b['id'])
        with self.assertRaises(ValueError):
            require_distinct(a, b)

    def test_different_model_bytes_and_missing_file(self):
        a = vision_identity(self.worker('a', b'model', b'projection'))
        worker = self.worker('b', b'other model', b'projection')
        require_distinct(a, vision_identity(worker))
        worker.model.unlink()
        with self.assertRaises(FileNotFoundError):
            vision_identity(worker)
