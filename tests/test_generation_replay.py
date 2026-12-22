import json
import tempfile
import unittest
from pathlib import Path
from zhengdao.generation_replay import snapshot, parent_snapshot, WEIGHT
from zhengdao.checkpoint import fingerprint


class ReplayTests(unittest.TestCase):
    def test_parent_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def pair(name):
                p = root/name; p.mkdir()
                for f in ('source.png','target.png','mask.png','edit.json'):
                    (p/f).write_text(name+f)
                return p
            a,b,c = map(pair, ('a','b','c'))
            history = snapshot([a],[b])
            parent = root/'parent'; parent.mkdir(); (parent/WEIGHT).write_bytes(b'weights')
            (parent/'training.json').write_text(json.dumps(dict(base_snapshot={'base':'hash'}, adapter_sha256=fingerprint(parent/WEIGHT), replay_snapshot=history)))
            parent_snapshot(parent, {'base':'hash'}, snapshot([a,c],[b]))
            with self.assertRaises(ValueError): parent_snapshot(parent, {'base':'hash'}, snapshot([c],[b]))
            with self.assertRaises(ValueError): parent_snapshot(parent, {'base':'hash'}, snapshot([a],[c]))
            (parent/WEIGHT).write_bytes(b'changed')
            with self.assertRaises(ValueError): parent_snapshot(parent, {'base':'hash'}, history)
            with self.assertRaises(ValueError): snapshot([a],[a])
