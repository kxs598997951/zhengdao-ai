import unittest
from types import SimpleNamespace
import numpy as np
from zhengdao.raw_input import decode_raw

class RawTest(unittest.TestCase):
    def test_decode_contract(self):
        class Fake:
            sizes=SimpleNamespace(width=8,height=6)
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def postprocess(self,**kwargs):
                assert kwargs["output_bps"]==8 and not kwargs["half_size"]
                return np.zeros((6,8,3),np.uint8)
        decoder=SimpleNamespace(imread=lambda p:Fake(),ColorSpace=SimpleNamespace(sRGB=1))
        frame=decode_raw("test.CR3",decoder=decoder)
        self.assertEqual(frame.rgb.shape,(6,8,3))
        self.assertTrue(frame.icc)
