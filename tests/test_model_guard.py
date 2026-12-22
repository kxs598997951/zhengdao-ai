import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zhengdao.model_guard import ModelGuard

class GuardTests(unittest.TestCase):
    def test_unchanged_and_mutated(self):
        with tempfile.TemporaryDirectory() as d:
            a,b = Path(d)/'a', Path(d)/'b'
            a.write_bytes(b'a'); b.write_bytes(b'b')
            guard = ModelGuard(SimpleNamespace(model=a, mmproj=b))
            guard.check()
            a.write_bytes(b'changed')
            with self.assertRaises(RuntimeError): guard.check()
    def test_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,c = [Path(d)/x for x in 'abc']
            for p in (a,b,c): p.write_bytes(b'x')
            guard = ModelGuard(SimpleNamespace(model=a, mmproj=b))
            c.replace(b)
            with self.assertRaises(RuntimeError): guard.check()
