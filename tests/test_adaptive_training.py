import unittest
from types import SimpleNamespace
from zhengdao.adaptive_training import Footprint, TrainingPlan, plans, run_adaptive


def hw(device='cuda', vram=5.8, ram=10.0):
    return SimpleNamespace(device=device, free_vram=vram, free_ram=ram, status=lambda: dict(device=device, free_vram=vram, free_ram=ram))


class AdaptiveTraining(unittest.TestCase):
    def test_memory_not_model_name(self):
        model = Footprint(5, 6.5)
        small = plans(hw(), model)
        self.assertEqual(small[0], TrainingPlan('cuda', 'bfloat16', True, 'cpu'))
        self.assertEqual(small[1].device, 'cpu')
        self.assertEqual(plans(hw(vram=20,ram=30),model)[0], TrainingPlan('cuda','bfloat16',False,'cuda'))
        self.assertEqual(plans(hw(vram=2),model)[0].device,'cpu')
        self.assertEqual(plans(hw('cpu',0,3),model),[])

    def test_retry_reprobes_and_preserves_input(self):
        seen, clean, probes = [], [], []
        def inspect():
            probes.append(1)
            return hw()
        def attempt(plan):
            seen.append(plan)
            if plan.device=='cuda':
                raise RuntimeError('CUDA out of memory')
            return 'same-model-candidate'
        self.assertEqual(run_adaptive(Footprint(5,6.5),attempt,inspect=inspect,cleanup=lambda:clean.append(1),cuda_bf16=True),'same-model-candidate')
        self.assertEqual([p.device for p in seen],['cuda','cpu'])
        self.assertEqual(len(probes),3)
        self.assertEqual(len(clean),2)

    def test_nonresource_error_not_hidden(self):
        clean = []
        def attempt(plan): raise ValueError('bad data')
        with self.assertRaisesRegex(ValueError,'bad data'):
            run_adaptive(Footprint(1,1),attempt,inspect=hw,cleanup=lambda:clean.append(1),cuda_bf16=True)
        self.assertEqual(clean,[1])
        def oom(plan): raise MemoryError('exhausted')
        with self.assertRaisesRegex(RuntimeError,'相同模型训练未完成'):
            run_adaptive(Footprint(5,6.5),oom,inspect=hw,cleanup=lambda:None,cuda_bf16=True)

    def test_cpu_bf16_real_backward(self):
        import torch
        plan = plans(hw('cpu',0,8),Footprint(2,2))[0]
        self.assertEqual(plan.precision,'bfloat16')
        torch.manual_seed(42)
        layer = torch.nn.Linear(8,4,dtype=plan.dtype())
        before = layer.weight.detach().clone()
        optimizer = torch.optim.AdamW(layer.parameters(),lr=.05)
        with plan.saved_tensors():
            loss = layer(torch.randn(2,8,dtype=plan.dtype())).float().square().mean()
        loss.backward(); optimizer.step()
        self.assertFalse(torch.equal(before,layer.weight))

    def test_offload_context_preserves_gradients_on_cpu(self):
        import torch
        p = TrainingPlan('cuda','bfloat16',True,'cpu')
        a = torch.tensor([2.,3.],requires_grad=True)
        with p.saved_tensors():
            loss = (a*a).sum()
        loss.backward()
        torch.testing.assert_close(a.grad,torch.tensor([4.,6.]))
