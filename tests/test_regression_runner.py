import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from zhengdao.regression_runner import run

class RegressionRunner(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name);self.tests=self.root/'tests';self.tests.mkdir();self.out=self.root/'result'
        package=self.root/'zhengdao';package.mkdir();(package/'__init__.py').touch()
        from zhengdao import regression_runner,process_tree
        for m in (regression_runner,process_tree):shutil.copyfile(m.__file__,package/Path(m.__file__).name)
    def fixture(self,name,body):
        (self.tests/name).write_text('import unittest\nclass T(unittest.TestCase):\n    def test_one(self):\n        '+body+'\n',encoding='utf-8')
    def manifest(self,names):(self.tests/'required-regression.json').write_text(json.dumps(names),encoding='utf-8')
    def test_every_module(self):
        self.fixture('test_a.py','self.assertTrue(True)');self.fixture('test_b.py','self.assertTrue(True)');self.manifest(['test_a.py','test_b.py'])
        report=run(self.root,self.out,timeout=10);self.assertTrue(report['passed']);self.assertEqual(report['tests'],2)
    def test_missing_and_skipped_do_not_pass(self):
        self.fixture('test_a.py','self.skipTest("no hardware")');self.manifest(['test_a.py','test_b.py'])
        report=run(self.root,self.out,timeout=10);self.assertFalse(report['passed']);self.assertFalse(report['complete']);self.assertEqual(report['missing'],['test_b.py']);self.assertEqual(report['skipped'],1)
    def test_failure_continues(self):
        self.fixture('test_a.py','self.fail("fixture")');self.fixture('test_b.py','self.assertTrue(True)');self.manifest(['test_a.py','test_b.py'])
        report=run(self.root,self.out,timeout=10);self.assertFalse(report['passed']);self.assertTrue(report['complete']);self.assertEqual(report['tests'],2);self.assertEqual(report['failures'],1)
    def test_timeout_not_success(self):
        self.fixture('test_a.py','__import__("time").sleep(30)');self.manifest(['test_a.py'])
        report=run(self.root,self.out,timeout=1);self.assertFalse(report['passed']);self.assertIn('超时',report['rows'][0]['error'])
