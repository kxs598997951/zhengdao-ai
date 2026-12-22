import unittest
import torch
from zhengdao.train_memory import verify_lora_update, optimizer_for

class TrainingMemoryTest(unittest.TestCase):
    def test_real_optimizer_step(self):
        p = torch.nn.Parameter(torch.zeros(2, 2))
        opt = optimizer_for([p])
        with self.assertRaises(ValueError):
            verify_lora_update({'block.lora_B.weight': p})
        (p-1).square().mean().backward()
        opt.step()
        verify_lora_update({'block.lora_B.weight': p})
        self.assertFalse(opt.defaults['foreach'])
    def test_invalid_weights(self):
        for weights in ({}, {'block.lora_B.weight': torch.tensor([float('nan')])},
                        {'block.lora_A.weight': torch.ones(1)}):
            with self.assertRaises(ValueError):
                verify_lora_update(weights)
