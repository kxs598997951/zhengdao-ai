import unittest
import json
from zhengdao.locator import polygon_mask

class LocatorTest(unittest.TestCase):
    def test_thin_rail(self):
        m=polygon_mask((100,200),json.dumps([[[0,480],[1000,480],[1000,520],[0,520]]]))
        self.assertTrue(m[50,100])
        self.assertFalse(m[20,100])
        self.assertLess(m.mean(),0.1)
    def test_reject(self):
        for p in ["bad","[]","[[[0,0],[1000,0],[1000,1000],[0,1000]]]","[[[0,0],[1001,0],[0,100]]]"]:
            with self.assertRaises(ValueError):polygon_mask((100,200),p)
