import subprocess
import sys
import threading
import unittest
from zhengdao.cancellation import Cancelled, check, scope, watch
from zhengdao.process_tree import spawn_options, stop_tree


class CancellationTest(unittest.TestCase):
    def test_scope_cleared(self):
        event = threading.Event()
        with self.assertRaises(Cancelled):
            with scope(event):
                event.set()
                check()
        check()

    def test_cancel_worker(self):
        event = threading.Event()
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], **spawn_options())
        timer = threading.Timer(.2, event.set)
        timer.start()
        try:
            with self.assertRaises(Cancelled):
                with scope(event), watch(child):
                    child.wait(timeout=5)
            self.assertIsNotNone(child.poll())
        finally:
            timer.cancel()
            stop_tree(child)
