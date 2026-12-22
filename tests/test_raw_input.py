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

class ImportTest(unittest.TestCase):
    def test_content_routing(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from zhengdao.core import load_image_file
        with TemporaryDirectory() as folder:
            path = Path(folder) / "原图.jpg"
            header = b"\x00\x00\x00\x18ftypcrx "
            path.write_bytes(header)
            with patch("zhengdao.raw_input.decode_raw") as decode:
                load_image_file(path)
                decode.assert_called_once_with(path)
            self.assertEqual(path.read_bytes(), header)
            path.write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError, "无法识别"):
                load_image_file(path)
            path = path.with_suffix(".CR3")
            Image.new("RGB",(32,24)).save(path,format="JPEG")
            self.assertEqual(load_image_file(path).rgb.shape, (24,32,3))
