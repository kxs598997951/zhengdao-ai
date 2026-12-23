import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zhengdao.storage import resolve_layout, data_root, describe
from zhengdao.learning_jobs import main as training_main
from zhengdao.evaluation_jobs import main as evaluation_main


class LayoutTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root/'F drive project'
        self.project.mkdir()
        self.legacy = self.root/'legacy'

    def layout(self, **kw):
        return resolve_layout(self.project, legacy=self.legacy, environ={}, **kw)

    def test_model_and_data_resolved_once(self):
        models, data = self.layout()
        self.assertEqual(models, self.project/'models')
        self.assertEqual(data, self.project/'local-data')
        external = self.root/'model disk'
        self.assertEqual(self.layout(models=external), (external, data))
        self.assertEqual(self.layout(models=external, personal=self.project/'my-data'), (external,self.project/'my-data'))
        self.assertFalse(models.exists())
        self.assertFalse(data.exists())

    def test_recognize_project_legacy_without_copying(self):
        legacy = self.project/'.zhengdao-ai'
        legacy.mkdir()
        (legacy/'style.sqlite').write_bytes(b'previous')
        self.assertEqual(self.layout()[1],legacy)
        self.assertEqual((legacy/'style.sqlite').read_bytes(),b'previous')
        self.assertFalse((self.project/'local-data').exists())

    def test_conflicting_old_data_rejected(self):
        for d in (self.project/'.zhengdao-ai',self.project/'local-data',self.legacy):
            d.mkdir(); (d/'marker').write_bytes(b'keep')
        with self.assertRaises(ValueError): self.layout()
        self.assertEqual(self.layout(personal=self.project/'local-data')[1],self.project/'local-data')

    def test_model_and_data_protected_from_overlap(self):
        for path in (self.project,self.project/'local-data',self.project/'zhengdao',self.project/'.bootstrap',self.root):
            with self.subTest(path=path), self.assertRaises(ValueError): self.layout(models=path)
        for path in (self.project/'zhengdao/data',self.project/'scripts',self.project/'models'):
            with self.subTest(path=path), self.assertRaises(ValueError): self.layout(personal=path)
        with self.assertRaises(ValueError): self.layout(models=self.root/'custom',personal=self.root/'custom/data')

    def test_direct_workers_initialize_cache_before_dispatch(self):
        missing = self.root/'missing-request'
        with patch('zhengdao.storage.configure_cache') as cache:
            with self.assertRaises(FileNotFoundError): training_main(missing)
            cache.assert_called_once_with()
        with patch('zhengdao.storage.configure_cache') as cache:
            with self.assertRaises(FileNotFoundError): evaluation_main(missing)
            cache.assert_called_once_with()

    def test_unavailable_disk_does_not_loop(self):
        # Simulate Windows drive root that does not exist.
        with patch.object(Path, 'exists', return_value=False):
            with self.assertRaisesRegex(OSError,'存储磁盘不可用'): describe(self.project/'data',self.project/'models',self.project)
