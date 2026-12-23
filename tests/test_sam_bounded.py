import unittest
from types import SimpleNamespace
import numpy as np
from zhengdao.sam_segmentation import bounded_refine, prompts, choose_mask
from zhengdao.sam_auto import device_candidates

class Predictor:
    def __init__(self): self.calls=0;self.reset=False
    def set_image(self,rgb): self.rgb=rgb;self.calls+=1
    def predict(self,point_coords,point_labels,box,multimask_output):
        mask=self.rgb[:,:,0]>0
        return np.stack([mask,np.ones_like(mask)]),np.array([.6,.99]),None
    def reset_predictor(self): self.reset=True

class BoundedSAM(unittest.TestCase):
    def test_disconnected(self):
        p=Predictor();mask=np.zeros((100,200),bool);mask[10:20,10:25]=True;mask[80:90,160:175]=True
        rgb=np.repeat((mask.astype(np.uint8)*255)[:,:,None],3,axis=2)
        np.testing.assert_array_equal(bounded_refine(rgb,mask,p),mask)
        self.assertEqual(p.calls,2);self.assertTrue(p.reset)
    def test_thin_target(self):
        p=Predictor();mask=np.zeros((120,240),bool);mask[50:53,20:220]=True
        rgb=np.repeat((mask.astype(np.uint8)*255)[:,:,None],3,axis=2)
        np.testing.assert_array_equal(bounded_refine(rgb,mask,p),mask)
    def test_hole_preserved(self):
        p=Predictor();mask=np.zeros((100,100),bool);mask[20:80,20:80]=True;mask[30:70,30:70]=False
        rgb=np.repeat((mask.astype(np.uint8)*255)[:,:,None],3,axis=2)
        np.testing.assert_array_equal(bounded_refine(rgb,mask,p),mask)
    def test_spill_rejected(self):
        p=Predictor();mask=np.zeros((100,100),bool);mask[40:60,40:60]=True
        rgb=np.ones((100,100,3),np.uint8)*255
        with self.assertRaises(ValueError): bounded_refine(rgb,mask,p)
        self.assertTrue(p.reset)
    def test_wrong_high_score_rejected(self):
        mask=np.zeros((40,40),bool);mask[10:30,10:30]=True
        points,labels=prompts(mask,mask)
        wrong=mask.copy();wrong[0:8,0:8]=True
        chosen=choose_mask(np.stack([wrong,mask]),[.99,.1],mask,mask,points,labels)
        np.testing.assert_array_equal(chosen,mask)
    def test_device(self):
        self.assertEqual(device_candidates(SimpleNamespace(device='cuda',free_ram=9.65,free_vram=5.01)),('cuda','cpu'))
        self.assertEqual(device_candidates(SimpleNamespace(device='cuda',free_ram=5,free_vram=1)),('cpu',))
        with self.assertRaises(ValueError): device_candidates(SimpleNamespace(device='cpu',free_ram=3))

    def test_no_join_disjoint(self):
        mask=np.zeros((100,100),bool);mask[20:60,20:40]=True;mask[20:60,42:60]=True
        rgb=np.repeat((mask.astype(np.uint8)*255)[:,:,None],3,axis=2)
        class Bridge(Predictor):
            def predict(self,point_coords,point_labels,box,multimask_output):
                x,y,X,Y=box.astype(int);m=np.zeros(self.rgb.shape[:2],bool)
                m[y:Y+1,max(0,x-2):X+3]=True
                return np.stack([m]),np.array([.99]),None
        with self.assertRaises(ValueError): bounded_refine(rgb,mask,Bridge())
