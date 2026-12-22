import unittest
import numpy as np
import torch
from zhengdao.generation_alignment import aligned_crop


class AlignmentTest(unittest.TestCase):
    def test_hidden_pixels_never_leak(self):
        for shape,side in [((301,701),128),((90,150),256),((700,301),128)]:
            with self.subTest(shape=shape,side=side):
                rng=np.random.default_rng(9)
                target=rng.integers(0,256,(*shape,3),dtype=np.uint8)
                mask=np.zeros(shape,bool); mask[20:31,40:43]=True
                source=target.copy(); source[mask]=0
                other=target.copy(); other[mask]=255
                t,v,m=aligned_crop(source,target,mask,side)
                _,v2,m2=aligned_crop(other,target,mask,side)
                self.assertEqual(t.shape,(1,3,side,side))
                self.assertTrue(torch.equal(m,m2))
                self.assertTrue(torch.equal(v,v2))
                self.assertTrue(torch.equal(v,t*(1-m)))
                self.assertTrue(m.any())
    def test_invalid_pair(self):
        a=np.zeros((20,30,3),np.uint8); b=a.copy(); b[0,0]=255
        m=np.zeros((20,30),bool); m[5:10,5:10]=True
        with self.assertRaises(ValueError): aligned_crop(a,b,m,64)
        with self.assertRaises(ValueError): aligned_crop(a,a,np.zeros_like(m),64)
