import unittest
from types import SimpleNamespace
from zhengdao.adaptive_training import Footprint, TrainingPlan, run_adaptive
class Policy(unittest.TestCase):
    def execute(self,hw,attempt,quantized=None):
        return run_adaptive(Footprint(5,5),attempt,inspect=lambda:hw,cleanup=lambda:None,cuda_bf16=True,quantized=quantized)
    def test_high_resource(self):
        self.assertEqual(self.execute(SimpleNamespace(device='cuda',free_ram=24,free_vram=12),lambda p:p).preparation_device,'cuda')
    def test_low_resource(self):
        self.assertTrue(self.execute(SimpleNamespace(device='cuda',free_ram=12,free_vram=6),lambda p:p).activation_offload)
    def test_quantized_fallback(self):
        q=TrainingPlan('cuda:0','float16',True); seen=[]
        def attempt(p):
            seen.append(p.device)
            if p.device=='cuda': raise RuntimeError('out of memory')
            return p
        self.assertEqual(self.execute(SimpleNamespace(device='cuda',free_ram=12,free_vram=6),attempt,lambda:q),q)
        self.assertEqual(seen,['cuda','cuda:0'])
    def test_quantized_rejected(self):
        def reject(): raise ValueError('kernel unsupported')
        self.assertEqual(self.execute(SimpleNamespace(device='cuda',free_ram=12,free_vram=3),lambda p:p,reject).device,'cpu')
    def test_no_silent_retry(self):
        seen=[]
        def fail(p): seen.append(p); raise ValueError('invalid data')
        with self.assertRaises(ValueError): self.execute(SimpleNamespace(device='cuda',free_ram=12,free_vram=6),fail)
        self.assertEqual(len(seen),1)
    def test_insufficient(self):
        with self.assertRaises(RuntimeError): self.execute(SimpleNamespace(device='cpu',free_ram=2,free_vram=0),lambda p:p)
