import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from zhengdao.vision_fit import fit
from zhengdao.checkpoint import Checkpoint


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(3, 4, bias=False).requires_grad_(False)
        self.adapter = torch.nn.Linear(3, 4, bias=False)

    def forward(self, x, labels):
        logits = self.base(x) + self.adapter(x)
        return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1,4), labels[:,1:].reshape(-1)))


class VisionFitTest(unittest.TestCase):
    def test_weighted_update_and_resume(self):
        torch.manual_seed(7)
        model = Tiny(); reference = Tiny(); reference.load_state_dict(model.state_dict())
        frozen = model.base.weight.detach().clone()
        initial = model.adapter.weight.detach().clone()
        data = [dict(x=torch.randn(1,4,3),labels=torch.tensor([[-100,-100,-100,1]])),
                dict(x=torch.randn(1,4,3),labels=torch.tensor([[-100,2,3,0]]))]
        opt = torch.optim.AdamW(reference.adapter.parameters(),lr=5e-5)
        loss = (reference(**data[0]).loss + 3*reference(**data[1]).loss)/4
        loss.backward(); torch.nn.utils.clip_grad_norm_(reference.adapter.parameters(),1.0); opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            cp = Checkpoint(Path(tmp)/'resume.safetensors',{'recipe':3},1)
            factories = [lambda d=d:d for d in data]
            losses = fit(model,factories,2,'cpu',checkpoint=cp,accumulation=2)
            self.assertAlmostEqual(losses[0],loss.item(),places=6)
            self.assertTrue(torch.allclose(model.adapter.weight,reference.adapter.weight,atol=1e-7,rtol=0))
            self.assertTrue(torch.equal(model.base.weight,frozen))
            self.assertFalse(torch.equal(model.adapter.weight,initial))
            resumed = Tiny(); resumed.base.weight.data.copy_(frozen)
            self.assertEqual(fit(resumed,factories,2,'cpu',checkpoint=cp,accumulation=2),losses)
            self.assertTrue(torch.equal(resumed.adapter.weight,model.adapter.weight))

    def test_no_assistant_tokens(self):
        model=Tiny()
        with self.assertRaisesRegex(ValueError,'token'):
            fit(model,[lambda:dict(x=torch.zeros(1,3,3),labels=torch.full((1,3),-100))],1,'cpu')
