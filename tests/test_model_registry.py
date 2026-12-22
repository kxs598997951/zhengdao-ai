from approval_fixture import comprehensive
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import Registry, WEIGHT


class ModelRegistry(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root = Path(t.name); self.base = self.root/'base'; self.base.mkdir()
        (self.base/'model.safetensors').write_bytes(b'base')
        self.registry = Registry(self.root/'registry.json',self.base)

    def candidate(self, version, passed=True):
        path = self.root/version; path.mkdir()
        (path/WEIGHT).write_bytes(version.encode())
        (path/'training.json').write_text(json.dumps(dict(status='candidate_unverified',base_snapshot=tree_snapshot(self.base),adapter_sha256=fingerprint(path/WEIGHT))))
        report = path/'report.json'
        report.write_text(json.dumps(dict(schema=1,adapter_sha256=fingerprint(path/WEIGHT),samples=25,
            reconstruction_screen_passed=passed,semantic_review_required=True)))
        return path,report

    def approve(self, version, passed=True):
        a,b = self.candidate(version,passed)
        with self.assertRaises(ValueError):
            self.registry.approve(version,a,b,'reviewer','independent review')
        full = comprehensive(self.root,a,'generation',b,tree_snapshot(self.base),{WEIGHT:fingerprint(a/WEIGHT)})
        self.registry.approve(version,a,full,'reviewer','independent review')
        return a,b

    def test_approval_not_activation_and_rollback(self):
        self.assertIsNone(self.registry.current())
        a,_ = self.approve('v1'); b,_ = self.approve('v2')
        self.assertIsNone(self.registry.current())
        self.registry.activate('v1'); self.assertEqual(self.registry.current(),a)
        self.registry.activate('v2'); self.assertEqual(self.registry.current(),b)
        self.registry.rollback(); self.assertEqual(self.registry.current(),a)
        self.registry.rollback(); self.assertIsNone(self.registry.current())
        with self.assertRaises(ValueError): self.registry.rollback()

    def test_invalid_and_modified_candidate(self):
        with self.assertRaises(ValueError): self.approve('bad',False)
        with self.assertRaises(ValueError): self.registry.activate('bad')
        a,b = self.approve('v1'); self.registry.activate('v1')
        b.write_text(b.read_text()+' ')
        with self.assertRaises(ValueError): self.registry.current()
        self.registry.rollback(); self.assertIsNone(self.registry.current())
        with self.assertRaises(ValueError): self.registry.activate('v1')

    def test_failed_activation_keeps_old_pointer(self):
        a,_ = self.approve('v1'); self.approve('v2'); self.registry.activate('v1')
        with patch('os.replace',side_effect=OSError('disk full')):
            with self.assertRaises(OSError): self.registry.activate('v2')
        self.assertEqual(self.registry.current(),a)
