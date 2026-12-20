import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from zhengdao.checkpoint import Checkpoint, seed_step
from zhengdao.replay import snapshot, require_history


class Checkpoints(unittest.TestCase):
    def test_exact_resume_with_real_adamw_and_dropout(self):
        def fresh():
            torch.manual_seed(7)
            model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Dropout(.3), torch.nn.Linear(6, 1))
            model[0].requires_grad_(False)
            return model, torch.optim.AdamW(model[2].parameters(), lr=.01)
        def run(model, opt, start, stop, cp=None, losses=None):
            losses = [] if losses is None else losses
            for i in range(start, stop):
                seed_step(19, i)
                opt.zero_grad()
                loss = model(torch.randn(2, 4)).square().mean()
                loss.backward(); opt.step(); losses.append(loss.item())
                if cp: cp.maybe_save(model, opt, losses)
            return losses
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoint(Path(tmp)/'resume.safetensors', {'data':'v1'}, 8, 2)
            a, oa = fresh(); expected = run(a, oa, 0, 8)
            b, ob = fresh(); run(b, ob, 0, 5, cp)
            c, oc = fresh(); old = cp.restore(c, oc)
            self.assertEqual(len(old), 4)
            actual = run(c, oc, len(old), 8, cp, old)
            self.assertEqual(actual, expected)
            for p, q in zip(a.parameters(), c.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            self.assertEqual(len(cp.restore(c, oc)), 8)

    def test_identity_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'resume.safetensors'
            m = torch.nn.Linear(2, 1); o = torch.optim.AdamW(m.parameters())
            cp = Checkpoint(path, {'seed':1}, 4, 1)
            cp.save(m, o, [1.0]); before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                Checkpoint(path, {'seed':2}, 4).restore(m, o)
            with patch('os.replace', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError): cp.save(m, o, [1., .5])
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(cp.restore(m,o), [1.])
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_replay_and_frozen_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('a','b','c'): (root/name).write_bytes(name.encode())
            def row(name): return {'answer':name,'images':[{'path':str(root/name),'label':'photo'}]}
            parent = snapshot({'train':[row('a')],'holdout':[row('b')]},root)
            current = snapshot({'train':[row('a'),row('c')],'holdout':[row('b')]},root)
            require_history(parent,current)
            with self.assertRaisesRegex(ValueError,'Historical'):
                require_history(parent,snapshot({'train':[row('c')],'holdout':[row('b')]},root))
            (root/'b').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'holdout'):
                require_history(parent,snapshot({'train':[row('a')],'holdout':[row('b')]},root))
            with self.assertRaises(ValueError): require_history(None,current)
