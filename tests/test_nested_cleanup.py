import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil
from zhengdao.process_tree import spawn_options, stop_tree


class NestedCleanup(unittest.TestCase):
    def test_nested_session_is_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp)/'pid'
            code = ('import subprocess,sys,time; from pathlib import Path; '
                    'from zhengdao.process_tree import spawn_options; '
                    'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"], **spawn_options()); '
                    'Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)')
            child = subprocess.Popen([sys.executable, '-c', code, str(ready)], **spawn_options())
            descendant = None
            try:
                deadline = time.monotonic()+5
                while not ready.exists() and time.monotonic()<deadline:
                    time.sleep(.05)
                descendant = psutil.Process(int(ready.read_text()))
                stop_tree(child)
                self.assertIsNotNone(child.poll())
                deadline = time.monotonic()+5
                while descendant.is_running() and time.monotonic()<deadline:
                    try:
                        if descendant.status()==psutil.STATUS_ZOMBIE:
                            break
                    except psutil.NoSuchProcess:
                        break
                    time.sleep(.05)
                try:
                    self.assertTrue(not descendant.is_running() or descendant.status()==psutil.STATUS_ZOMBIE)
                except psutil.NoSuchProcess:
                    pass
            finally:
                if child.poll() is None:
                    stop_tree(child)
                if descendant is not None and descendant.is_running():
                    try: descendant.kill()
                    except psutil.NoSuchProcess: pass
