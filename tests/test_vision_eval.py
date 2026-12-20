import unittest
from types import SimpleNamespace

from zhengdao.vision_eval import compare, measure


class VisionEval(unittest.TestCase):
    def test_real_torch_evaluation(self):
        import torch
        from torch.nn import functional as F
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.zeros(2))
            def forward(self, labels):
                assert not self.training and not torch.is_grad_enabled()
                target = labels[:, 1:].reshape(-1)
                return SimpleNamespace(loss=F.cross_entropy(self.logits.expand(target.numel(), -1), target))
        model = Tiny()
        batch = lambda: {'labels': torch.tensor([[-100, 1, 1]])}
        before = measure(model, [batch], 'cpu')
        self.assertTrue(model.training)
        self.assertIsNone(model.logits.grad)
        self.assertEqual(before['tokens'], 2)
        with torch.no_grad():
            model.logits[1] = 2
        after = measure(model, [batch], 'cpu')
        result = compare(before, after)
        self.assertTrue(result['loss_improved'])
        self.assertFalse(result['approved_for_activation'])
        self.assertTrue(result['semantic_review_required'])
        with self.assertRaises(ValueError):
            compare(before, measure(model, [lambda: {'labels': torch.tensor([[-100, 1]])}], 'cpu'))

    def test_bad_holdout_restores_mode(self):
        import torch
        class Bad(torch.nn.Module):
            def forward(self, **kwargs):
                return SimpleNamespace(loss=torch.tensor(float('nan')))
        model = Bad()
        model.train()
        with self.assertRaises(ValueError):
            measure(model, [lambda: {'labels': torch.tensor([[-100, 1]])}], 'cpu')
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            measure(model, [], 'cpu')
        with self.assertRaises(ValueError):
            measure(model, [lambda: {'labels': torch.tensor([[-100, -100]])}], 'cpu')
