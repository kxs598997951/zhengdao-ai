import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zhengdao.isolated import run_stage
from zhengdao.xl_retry import StageError


class StageTimeoutTest(unittest.TestCase):
    def test_timeout_reaps_worker(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'sleep_stage.py').write_text('import time; time.sleep(60)')
            children = []
            original = subprocess.Popen
            def spawn(*args, **kwargs):
                child = original(*args, **kwargs)
                children.append(child)
                return child
            with patch.dict(os.environ, {'PYTHONPATH': d}), patch('zhengdao.isolated.subprocess.Popen', side_effect=spawn):
                with self.assertRaises(StageError) as ctx:
                    run_stage('sleep_stage', {}, timeout=0.2)
            self.assertFalse(ctx.exception.resource)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())

    def test_invalid_timeout(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                run_stage('unused', {}, timeout=value)
