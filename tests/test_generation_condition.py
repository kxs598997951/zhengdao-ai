import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from zhengdao.generation_condition import condition
from zhengdao.training_schedule import LatentCache


class ConditioningTest(unittest.TestCase):
    def test_cache_roundtrip(self):
        target = torch.ones(1,3,16,24)
        mask = torch.zeros(1,1,16,24); mask[:,:,3:7,5:9] = 1
        visible = target*(1-mask)
        def encode(x):
            z = torch.nn.functional.avg_pool2d(x.mean(1,keepdim=True),8).repeat(1,4,1,1)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda:z))
        pipe = SimpleNamespace(vae=SimpleNamespace(encode=encode,config=SimpleNamespace(scaling_factor=.5)),
                               encode_prompt=lambda **kw:(torch.ones(1,2,8),None,torch.ones(1,4),None))
        sample = condition(pipe,('restore',target,visible,mask),'cpu')
        self.assertEqual(sample[0].shape,(1,4,2,3))
        self.assertEqual(sample[-1].tolist(),[[16,24,0,0,16,24]])
        self.assertEqual(sample[2].sum().item(),2)
        with tempfile.TemporaryDirectory() as tmp:
            cache=LatentCache(Path(tmp)/'cache'); cache.append(sample)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(sample,cache[0])))
        with self.assertRaises(ValueError): condition(pipe,('restore',target,target,mask),'cpu')
        pipe.encode_prompt=lambda **kw:(torch.full((1,2,8),float('nan')),None,torch.ones(1,4),None)
        with self.assertRaises(ValueError): condition(pipe,('restore',target,visible,mask),'cpu')
