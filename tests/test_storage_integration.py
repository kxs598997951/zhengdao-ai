import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from zhengdao.isolated import run_stage
from zhengdao.native_actions import NativeActions
from zhengdao.storage import configure_cache
from zhengdao.xl_retry import StageError


class StorageIntegration(unittest.TestCase):
    def test_real_stage_uses_project_disk_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root/'project'; project.mkdir()
            (root/'fixture_stage.py').write_text(
                "import json,sys\nfrom pathlib import Path\np=Path(sys.argv[1])\n"
                "(p/'report.json').write_text(json.dumps({'ok':True,'root':str(p)}))\n")
            previous = tempfile.tempdir
            try:
                with patch.dict(os.environ,{'PYTHONPATH':str(root)}):
                    paths=configure_cache(project)
                    report,_=run_stage('fixture_stage',{},timeout=5)
                    self.assertEqual(Path(report['root']).parent,paths['ZHENGDAO_STAGE_DIR'])
                    self.assertEqual(list(paths['ZHENGDAO_STAGE_DIR'].iterdir()),[])
                    (root/'sleep_stage.py').write_text('import time; time.sleep(60)')
                    with self.assertRaises(StageError): run_stage('sleep_stage',{},timeout=.2)
                    self.assertEqual(list(paths['ZHENGDAO_STAGE_DIR'].iterdir()),[])
            finally:
                tempfile.tempdir=previous

    def test_storage_report_available_without_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'local-data'
            def forbidden(): raise AssertionError('storage query must not acquire model resources')
            jobs=SimpleNamespace(root=data/'learning/jobs',models=root/'models',busy=forbidden)
            api=NativeActions(None,jobs,None,None,lease=None,release=forbidden)
            report=api.dispatch('storage',{})
            self.assertEqual(report['data'],str(data))
            self.assertEqual(report['database'],str(data/'learning/photos.sqlite3'))
            self.assertFalse(data.exists())
