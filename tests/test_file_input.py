import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.core import load_image, load_image_file

class FileInputTest(unittest.TestCase):
    def test_original_size_and_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"large.jpg"
            rgb=np.random.default_rng(7).integers(0,256,(4000,6000,3),dtype=np.uint8)
            Image.fromarray(rgb).save(p,quality=100,subsampling=0)
            self.assertGreater(p.stat().st_size,20_000_000)
            frame=load_image_file(p)
            self.assertEqual(frame.rgb.shape,(4000,6000,3))
            np.testing.assert_array_equal(frame.rgb,load_image(p.read_bytes()).rgb)
