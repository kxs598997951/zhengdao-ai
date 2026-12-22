import unittest
import torch
from torch import nn
from zhengdao.xl_quant import Int8Linear, quantize_attention


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(128, 128)
        self.to_out = nn.Sequential(nn.Linear(128, 128))
        self.other = nn.Linear(128, 128)

    def forward(self, x):
        return self.to_out(self.to_q(x)) + self.other(x)


class IntegrationTest(unittest.TestCase):
    def test_selective_conversion(self):
        torch.manual_seed(42)
        model = Fixture().half().eval()
        x = torch.randn(2, 128).half()
        with torch.no_grad():
            baseline = model(x)
            report = quantize_attention(model)
            result = model(x)
        self.assertEqual(report['layers'], 2)
        self.assertLess(report['after_bytes'], report['before_bytes'])
        self.assertIsInstance(model.to_q, Int8Linear)
        self.assertIsInstance(model.to_out[0], Int8Linear)
        self.assertIsInstance(model.other, nn.Linear)
        self.assertLess(((result-baseline).float().norm()/baseline.float().norm()).item(), .02)

    def test_reject_unsupported(self):
        with self.assertRaises(ValueError):
            quantize_attention(Fixture())
        with self.assertRaises(ValueError):
            quantize_attention(nn.Linear(128, 128).half())
