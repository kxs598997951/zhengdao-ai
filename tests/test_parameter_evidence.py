import unittest
import torch
from zhengdao.parameter_evidence import parameter_digest, require_change


class EvidenceTests(unittest.TestCase):
    def test_real_optimizer_step(self):
        model = torch.nn.Linear(2, 1)
        before = parameter_digest(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.ones(1,2)).sum().backward()
        optimizer.step()
        self.assertTrue(require_change(before, parameter_digest(model))['changed'])

    def test_unchanged_and_frozen(self):
        model = torch.nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        before = parameter_digest(model)
        with torch.no_grad(): model.bias.add_(1)
        with self.assertRaises(ValueError): require_change(before, parameter_digest(model))

    def test_nonfinite(self):
        model = torch.nn.Linear(2, 1)
        with torch.no_grad(): model.weight.fill_(float('nan'))
        with self.assertRaises(ValueError): parameter_digest(model)
