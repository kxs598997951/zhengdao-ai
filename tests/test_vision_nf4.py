import unittest
from zhengdao.vision_nf4 import estimate, NF4Plan

class NF4Test(unittest.TestCase):
    def test_estimates(self):
        self.assertTrue(estimate(8.3,10,5.5))
        self.assertFalse(estimate(8.3,8,5.5))
        self.assertFalse(estimate(8.3,10,4))
        self.assertEqual(NF4Plan().status()["quantization"],"nf4")
