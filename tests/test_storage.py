import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zhengdao.storage import data_root, configure_cache, stage_root, describe


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root/'project space'
        self.project.mkdir()
        self.legacy = self.root/'old-home'/'.zhengdao-ai'
        self.local = self.project/'local-data'

    def choose(self, explicit=None, **options):
        return data_root(self.project, explicit, legacy=self.legacy, **({'environ': {}} | options))

    def test_fresh_defaults_to_project(self):
        self.assertEqual(self.choose(), self.local)
        self.assertFalse(self.local.exists())
        self.assertFalse(self.legacy.exists())

    def test_legacy_is_reused_without_copy(self):
        self.legacy.mkdir(parents=True)
        db = self.legacy/'style.sqlite'; db.write_bytes(b'old')
        self.assertEqual(self.choose(), self.legacy)
        self.assertEqual(db.read_bytes(), b'old')
        self.assertFalse(self.local.exists())

    def test_conflict_requires_explicit_choice(self):
        for folder in (self.local, self.legacy):
            folder.mkdir(parents=True)
            (folder/'marker').write_text(folder.name)
        with self.assertRaisesRegex(ValueError,'禁止自动合并'): self.choose()
        self.assertEqual(self.choose(self.local), self.local)
        self.assertEqual(self.choose(environ={'ZHENGDAO_DATA_DIR':str(self.legacy)}), self.legacy)
        self.assertEqual(self.choose(self.local,environ={'ZHENGDAO_DATA_DIR':str(self.legacy)}),self.local)
        self.assertTrue((self.legacy/'marker').exists())

    def test_empty_legacy_does_not_redirect(self):
        self.legacy.mkdir(parents=True)
        self.assertEqual(self.choose(),self.local)

    def test_reserved_and_nested_roots_rejected(self):
        custom = self.root/'separate-models'
        for path in (self.root,self.project,self.project/'models',self.project/'models/data',self.project/'.bootstrap/data',self.project/'.venv/data',custom,custom/'nested'):
            with self.subTest(path=path),self.assertRaises(ValueError): self.choose(path,models=custom)

    def test_cache_reuse_and_temp_location(self):
        old = self.project/'.bootstrap/cache/pip/partial'; old.parent.mkdir(parents=True); old.write_bytes(b'keep')
        previous = tempfile.tempdir
        try:
            with patch.dict(os.environ):
                paths=configure_cache(self.project)
                self.assertEqual(paths['PIP_CACHE_DIR'],old.parent)
                self.assertEqual(old.read_bytes(),b'keep')
                self.assertEqual(stage_root(self.project),self.project/'.bootstrap/temp/model-stages')
                with tempfile.TemporaryDirectory() as d:
                    self.assertTrue(Path(d).is_relative_to(self.project/'.bootstrap/temp'))
                self.assertTrue(all(Path(os.environ[k])==v and v.is_dir() for k,v in paths.items()))
        finally:
            tempfile.tempdir=previous

    def test_report_paths_without_creating_data(self):
        with patch.dict(os.environ,{'ZHENGDAO_STAGE_DIR':str(self.project/'.bootstrap/temp/model-stages')}):
            report=describe(self.local,self.project/'models',self.project)
        self.assertEqual(report['jobs'],str(self.local/'learning/jobs'))
        self.assertEqual(report['evaluations'],str(self.local/'learning/evaluations'))
        self.assertFalse(report['external_data'])
        self.assertGreaterEqual(report['data_free_gib'],0)
        self.assertFalse(self.local.exists())

    def test_stage_directory_without_launcher(self):
        with patch.dict(os.environ,{'ZHENGDAO_STAGE_DIR':''}):
            self.assertEqual(stage_root(self.project),self.project/'.bootstrap/temp/model-stages')
