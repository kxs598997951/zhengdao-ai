import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zhengdao.external_inference import reviewer_binding
from zhengdao.reviewer_provenance import validate


class ProvenanceTest(unittest.TestCase):
    def test_actual_files_and_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, mmproj = root/'model', root/'projection'
            model.write_bytes(b'reviewer'); mmproj.write_bytes(b'projection')
            worker = SimpleNamespace(model=model, mmproj=mmproj)
            meta = dict(base_snapshot={'base':'a'*64})
            record, _ = reviewer_binding(worker, 'upstream-b', 'upstream-a', dict(base=meta['base_snapshot'], current={}, parent=None))
            self.assertEqual(validate(record, meta)['id'], record['id'])
            with self.assertRaises(ValueError): validate({'model_sha256':record['model_sha256']}, meta)
            with self.assertRaises(ValueError): validate(record, dict(base_snapshot={'base':record['model_sha256']}))
            with self.assertRaises(ValueError): validate(dict(record, source='UPSTREAM-A'), meta)
            model.write_bytes(b'changed')
            with self.assertRaises(ValueError): validate(record, meta)
