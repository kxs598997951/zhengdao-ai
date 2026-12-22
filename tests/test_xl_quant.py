import unittest
import torch
from zhengdao.xl_quant import Int8Linear


class QuantTest(unittest.TestCase):
    def test_storage_and_forward(self):
        g = torch.Generator().manual_seed(42)
        w = torch.randn(128, 256, generator=g).half()
        b = torch.randn(128, generator=g).half()
        x = torch.randn(4, 256, generator=g).half()
        q = Int8Linear(w, b)
        ref = torch.nn.functional.linear(x, w, b)
        actual = q(x)
        relative = (actual.float()-ref.float()).norm()/ref.float().norm()
        self.assertLess(relative.item(), .02)
        self.assertLess(q.storage_bytes(), .55*(w.numel()*2+b.numel()*2))
        self.assertEqual(q.qweight.dtype, torch.int8)
        self.assertEqual(len(list(q.parameters())), 0)
        print(f'relative L2={relative.item():.6f}, bytes={q.storage_bytes()} vs {w.numel()*2+b.numel()*2}')

    def test_zero_and_tiny_rows(self):
        w = torch.tensor([[0., 0.], [1e-7, -1e-7]], dtype=torch.float16)
        q = Int8Linear(w)
        torch.testing.assert_close(q(torch.ones(1, 2, dtype=torch.float16)), torch.zeros(1, 2, dtype=torch.float16))
        self.assertTrue(torch.isfinite(q.scale).all())
        self.assertTrue((q.scale > 0).all())

    def test_invalid(self):
        for w in (torch.ones(2), torch.tensor([[float('nan')]])):
            with self.assertRaises(ValueError):
                Int8Linear(w)
