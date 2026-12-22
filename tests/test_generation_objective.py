import unittest
from types import SimpleNamespace
import torch
from zhengdao.generation_objective import inpaint_loss


class GenerationObjectiveTest(unittest.TestCase):
    def test_real_gradient(self):
        torch.manual_seed(1)
        base = torch.nn.Conv2d(9,4,1,bias=False).requires_grad_(False)
        a = torch.nn.Conv2d(9,2,1,bias=False)
        b = torch.nn.Conv2d(2,4,1,bias=False)
        frozen = base.weight.detach().clone()
        initial = b.weight.detach().clone()
        def model(x,t,**kw):
            return SimpleNamespace(sample=base(x)+b(a(x)))
        scheduler=SimpleNamespace(add_noise=lambda x,n,t:x+n)
        target=torch.randn(1,4,4,4); noise=torch.randn_like(target)
        mask=torch.zeros(1,1,4,4); mask[:,:,1:3,1:3]=1
        sample=(target,target*(1-mask),mask,torch.zeros(1,2,3),torch.zeros(1,3),torch.zeros(1,6))
        opt=torch.optim.AdamW(list(a.parameters())+list(b.parameters()),lr=.01)
        loss=inpaint_loss(model,scheduler,sample,noise,torch.tensor([1]))
        loss.backward(); opt.step()
        self.assertTrue(torch.equal(frozen,base.weight))
        self.assertFalse(torch.equal(initial,b.weight))
        with self.assertRaises(ValueError): inpaint_loss(model,scheduler,(*sample[:2],torch.zeros_like(mask),*sample[3:]),noise,torch.tensor([1]))

    def test_masked_reference(self):
        target=torch.zeros(1,4,2,2); mask=torch.tensor([[[[1.,0.],[0.,0.]]]])
        noise=torch.ones_like(target)
        pred=torch.full_like(target,100.); pred[:,:,0,0]=3
        model=lambda *a,**k:SimpleNamespace(sample=pred)
        scheduler=SimpleNamespace(add_noise=lambda x,n,t:x+n)
        sample=(target,target,mask,None,None,None)
        self.assertEqual(inpaint_loss(model,scheduler,sample,noise,torch.tensor([1])).item(),4.)
