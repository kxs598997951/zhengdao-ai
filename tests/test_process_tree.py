import subprocess
import sys
import unittest
from zhengdao.process_tree import spawn_options, stop_tree


class ProcessTreeTest(unittest.TestCase):
    def test_stop_owned_worker(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], **spawn_options())
        try:
            stop_tree(child)
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
