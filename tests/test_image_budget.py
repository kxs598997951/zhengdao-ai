import unittest
from types import SimpleNamespace
from zhengdao.image_budget import canvas_size, compact_for


class ImageBudgetTest(unittest.TestCase):
    def test_compact_canvas(self):
        for w,h in [(6000,4000),(6000,900),(900,6000),(1000,1000),(1,6000)]:
            nw,nh,pw,ph,_ = canvas_size(w,h,True)
            self.assertLessEqual(max(pw,ph),1024)
            self.assertEqual(pw%64+ph%64,0)
            self.assertGreaterEqual(pw,nw)
            self.assertGreaterEqual(ph,nh)
            normal=canvas_size(w,h)
            self.assertLess(pw*ph,normal[2]*normal[3])
    def test_policy(self):
        self.assertTrue(compact_for(SimpleNamespace(free_ram=9), 'sequential'))
        self.assertTrue(compact_for(SimpleNamespace(free_ram=9), 'model'))
        self.assertFalse(compact_for(SimpleNamespace(free_ram=20), 'model'))
