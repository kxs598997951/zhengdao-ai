import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import save_file, load_file
from zhengdao.generation_eval import measure, compare
from zhengdao.generation_weights import verify_saved


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Conv2d(9,2,1,bias=False)
        self.b = torch.nn.Conv2d(2,4,1,bias=False)
    def forward(self,x,t,**kwargs):
        return SimpleNamespace(sample=self.b(self.a(x)))


class GenerationEvalTest(unittest.TestCase):
    def test_two_rounds_and_paired_eval(self):
        torch.manual_seed(42)
        model=Tiny()
        scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=100),add_noise=lambda x,n,t:x+n)
        x=torch.zeros(1,4,4,4); mask=torch.ones(1,1,4,4)
        sample=(x,x,mask,torch.zeros(1,2,3),torch.zeros(1,3),torch.zeros(1,6))
        before=measure(model,scheduler,[sample], 'cpu',torch.float32,9)
        self.assertEqual(before,measure(model,scheduler,[sample],'cpu',torch.float32,9))
        self.assertTrue(model.training)
        def step(m):
            opt=torch.optim.AdamW(m.parameters(),lr=.01)
            m(torch.ones(1,9,4,4),None).sample.square().mean().backward(); opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'weights.safetensors'
            step(model)
            weights=model.state_dict()
            save_file({'unet.'+k:v for k,v in weights.items()},str(path))
            self.assertTrue(verify_saved(path,weights)['exact_match'])
            second=Tiny(); second.load_state_dict({k[5:]:v for k,v in load_file(str(path)).items()})
            self.assertEqual(measure(model,scheduler,[sample],'cpu',torch.float32,9),measure(second,scheduler,[sample],'cpu',torch.float32,9))
            step(second)
            with self.assertRaises(ValueError): verify_saved(path,second.state_dict())
            after=measure(second,scheduler,[sample],'cpu',torch.float32,9)
            self.assertFalse(compare(before,after)['approved_for_activation'])
        with self.assertRaises(ValueError): compare(before,[])
