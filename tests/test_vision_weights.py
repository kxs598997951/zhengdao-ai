import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from zhengdao.vision_weights import verify_weights


class VisionWeightsTest(unittest.TestCase):
    def test_two_rounds(self):
        torch.manual_seed(9)
        base = torch.randn(4,3)
        a = torch.nn.Parameter(torch.randn(2,3))
        b = torch.nn.Parameter(torch.zeros(4,2))
        x = torch.randn(8,3)
        y = torch.randn(8,4)
        def step(a,b):
            opt = torch.optim.AdamW([a,b],lr=.01)
            loss = ((x @ (base+b@a).T-y)**2).mean()
            loss.backward(); opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); path=folder/'adapter_model.safetensors'
            step(a,b)
            expected={'lora_A.weight':a,'lora_B.weight':b}
            save_file({k:v.detach() for k,v in expected.items()},str(path))
            self.assertTrue(verify_weights(folder,expected)['exact_match'])
            first={k:v.clone() for k,v in load_file(str(path)).items()}
            a2,b2=[torch.nn.Parameter(first[k].clone()) for k in expected]
            step(a2,b2)
            second=dict(zip(expected,[a2,b2]))
            with self.assertRaises(ValueError): verify_weights(folder,second)
            save_file({k:v.detach() for k,v in second.items()},str(path))
            self.assertTrue(verify_weights(folder,second)['exact_match'])
            self.assertFalse(torch.equal(first['lora_B.weight'],b2))
            with self.assertRaises(ValueError): verify_weights(folder,{'wrong':a2})
            with self.assertRaises(ValueError): verify_weights(folder,{'lora_A.weight':a2.double(),'lora_B.weight':b2})
