import unittest
import numpy as np
from zhengdao.segmentation import refine


class Predictor:
    def set_image(self, rgb): self.shape = rgb.shape[:2]; self.calls = 0; self.reset = False
    def predict(self, point_coords, point_labels, box, multimask_output):
        self.calls += 1
        x,y,w,h = box.astype(int)
        mask = np.zeros(self.shape, bool); mask[y:h+1,x:w+1] = True
        return np.stack([mask, np.ones_like(mask)]), np.array([.8,.99]), None
    def reset_predictor(self): self.reset = True


class SegmentationTests(unittest.TestCase):
    def test_disconnected_and_reject_full_image(self):
        rgb = np.zeros((20,30,3), np.uint8); proposal = np.zeros((20,30),bool)
        proposal[2:6,2:6] = True; proposal[12:16,20:25] = True
        p = Predictor()
        np.testing.assert_array_equal(refine(rgb,proposal,p),proposal)
        self.assertEqual(p.calls,2); self.assertTrue(p.reset)

    def test_invalid_output_resets(self):
        p = Predictor(); p.predict = lambda **kw: (np.zeros((1,2,2),bool), [1], None)
        with self.assertRaises(ValueError): refine(np.zeros((20,30,3),np.uint8),np.eye(20,30,dtype=bool),p)
        self.assertTrue(p.reset)
