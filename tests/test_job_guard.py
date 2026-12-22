import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zhengdao.job_guard import lease, occupied


class LeaseTest(unittest.TestCase):
    def test_real_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'resource.lock'
            code = 'from zhengdao.job_guard import lease; import sys;\nwith lease(sys.argv[1]):\n print("ready",flush=True); sys.stdin.read()'
            with subprocess.Popen([sys.executable,'-u','-c',code,str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as child:
                try:
                    self.assertEqual(child.stdout.readline().strip(),'ready')
                    self.assertTrue(occupied(path))
                    with self.assertRaises(BlockingIOError):
                        with lease(path): pass
                finally:
                    child.terminate(); child.wait(timeout=5)
            self.assertFalse(occupied(path))
            with lease(path): pass
