import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from zhengdao.cancellation import Cancelled, scope
from zhengdao.isolated import run_stage
from zhengdao.job_guard import lease, occupied
from zhengdao.xl_retry import StageError, retry_stage


class ResourceLifecycleTest(unittest.TestCase):
    def test_cancel_releases_lease_and_next_edit_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root/'resource.lock'
            (root/'stage.py').write_text(
                "import json,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\n"
                "if json.loads((p/'request.json').read_text()).get('sleep'): time.sleep(60)\n"
                "(p/'report.json').write_text(json.dumps({'ok':True}))\n", encoding='utf-8')
            event = threading.Event()
            with patch.dict(os.environ, {'PYTHONPATH': str(root)}):
                with self.assertRaises(Cancelled):
                    with lease(lock), scope(event):
                        self.assertTrue(occupied(lock))
                        timer = threading.Timer(.3, event.set)
                        timer.start()
                        try:
                            run_stage('stage', {'sleep': True}, timeout=5)
                        finally:
                            timer.cancel()
                self.assertFalse(occupied(lock))
                with lease(lock), scope(threading.Event()):
                    report, _ = run_stage('stage', {}, timeout=5)
                    self.assertTrue(report['ok'])
                self.assertFalse(occupied(lock))

    def test_timeout_is_not_a_resource_retry(self):
        attempts = []
        def fail(mode):
            attempts.append(mode)
            raise StageError('timeout', resource=False)
        with self.assertRaises(StageError):
            retry_stage(fail)
        self.assertEqual(attempts, ['full'])
