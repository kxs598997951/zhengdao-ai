import unittest
import torch
from zhengdao.quant_forward import blocked_linear


class BlockedLinearTest(unittest.TestCase):
    def test_matches_full_dequantization(self):
        g = torch.Generator().manual_seed(42)
        q = torch.randint(-127, 128, (519, 64), generator=g, dtype=torch.int8)
        s = torch.rand(519, 1, generator=g) / 127
        x = torch.randn(2, 3, 64, generator=g).half()
        b = torch.randn(519, generator=g).half()
        for bias in (None, b):
            ref = torch.nn.functional.linear(x, (q.float()*s).half(), bias)
            out = blocked_linear(x, q, s, bias, 128)
            torch.testing.assert_close(out, ref, rtol=.002, atol=.002)
            self.assertFalse(out.requires_grad)

    def test_invalid(self):
        q = torch.ones(2, 3, dtype=torch.int8)
        s = torch.ones(2, 1)
        with self.assertRaises(ValueError):
            blocked_linear(torch.ones(3), q, s, block_rows=0)
        with self.assertRaises(ValueError):
            blocked_linear(torch.ones(4), q, s)
