import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('apply_update', Path(__file__).resolve().parent.parent/'scripts'/'apply-update.py')
updater = importlib.util.module_from_spec(spec)
spec.loader.exec_module(updater)


class UpdateTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root = Path(t.name)/'F drive project'; self.root.mkdir()
        self.archive = self.root.parent/'source.zip'
        self.initial = {'zhengdao/__init__.py': b'__version__ = "0.1.7"\n', 'scripts/bootstrap.py': b'old code',
                        'models/sdxl/unet/model.safetensors': b'weight', 'models/qwen/model.part': b'download',
                        '.venv/Scripts/python.exe': b'venv', '.bootstrap/cache/pip/keep': b'cache',
                        'local-data/learning/photos.sqlite3': b'database', 'local-data/learning/jobs/r/output/.vision.resume.safetensors': b'checkpoint',
                        '.zhengdao-ai/style.sqlite': b'legacy', 'config.local.json': b'config', 'logs/bootstrap.log': b'log'}
        for k,v in self.initial.items():
            p=self.root/k; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(v)
        self.new = {'zhengdao/__init__.py': b'__version__ = "0.1.8-dev.127"\n', 'scripts/bootstrap.py': b'new code', 'zhengdao/storage.py':b'new file'}

    def make_zip(self, extras=(), files=None):
        with zipfile.ZipFile(self.archive,'w') as z:
            for k,v in (self.new if files is None else files).items(): z.writestr('project-commit/'+k,v)
            for k,v in extras: z.writestr(k,v)

    def assert_original(self):
        for k,v in self.initial.items(): self.assertEqual((self.root/k).read_bytes(),v,k)

    def test_dry_run_preserves_everything(self):
        self.make_zip()
        result=updater.apply_update(self.archive,self.root)
        self.assertFalse(result['applied']); self.assertEqual(len(result['files']),3)
        self.assert_original(); self.assertFalse((self.root/'.bootstrap/update-backups').exists())

    def test_apply_preserves_resources_and_backs_up_code(self):
        self.make_zip()
        result=updater.apply_update(self.archive,self.root,apply=True)
        self.assertTrue(result['applied']); backup=Path(result['backup'])
        for k,v in self.initial.items():
            if k in self.new: self.assertEqual((backup/k).read_bytes(),v)
            else: self.assertEqual((self.root/k).read_bytes(),v)
        for k,v in self.new.items(): self.assertEqual((self.root/k).read_bytes(),v)
        self.assertEqual(updater.apply_update(self.archive,self.root)['files'],[])

    def test_protected_paths_and_traversal(self):
        for name in ('project-commit/models/model.part','project-commit/.venv/Scripts/python.exe','project-commit/config.local.json','project-commit/local-data/db','project-commit/zhengdao/../config.local.json','project-commit/zhengdao/CON.py','project-commit/zhengdao/a.py:stream','project-commit/zhengdao/__INIT__.py'):
            with self.subTest(name=name):
                self.make_zip([(name,b'bad')])
                with self.assertRaises(ValueError): updater.apply_update(self.archive,self.root,apply=True)
                self.assert_original()

    def test_no_downgrade(self):
        self.make_zip(files=dict(self.new, **{'zhengdao/__init__.py':b'__version__ = "0.1.6"'}))
        with self.assertRaisesRegex(ValueError,'降级'): updater.apply_update(self.archive,self.root,apply=True)
        self.assert_original()

    def test_rollback_on_write_failure(self):
        self.make_zip()
        replace=updater.os.replace
        def fail(src,dest):
            if Path(dest).name=='__init__.py': raise OSError('simulated disk error')
            return replace(src,dest)
        with patch.object(updater.os,'replace',side_effect=fail):
            with self.assertRaises(OSError): updater.apply_update(self.archive,self.root,apply=True)
        self.assert_original(); self.assertFalse((self.root/'zhengdao/storage.py').exists())

    def test_reject_destination_symlink(self):
        self.make_zip()
        (self.root/'zhengdao/storage.py').symlink_to(self.root/'config.local.json')
        with self.assertRaises(ValueError): updater.apply_update(self.archive,self.root,apply=True)
        self.assert_original()

    def test_regression_manifest_allowed(self):
        manifest=b'["test_apply_update.py"]\n'
        self.make_zip(files=dict(self.new, **{'tests/required-regression.json':manifest}))
        result=updater.apply_update(self.archive,self.root,apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual((self.root/'tests/required-regression.json').read_bytes(),manifest)
        for k,v in self.initial.items():
            if k not in self.new:self.assertEqual((self.root/k).read_bytes(),v)

    def test_other_test_json_rejected(self):
        self.make_zip([('project-commit/tests/private-data.json',b'{}')])
        with self.assertRaises(ValueError):updater.apply_update(self.archive,self.root,apply=True)
        self.assert_original()
