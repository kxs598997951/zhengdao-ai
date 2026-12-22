import unittest
from PIL import Image
from zhengdao.batch_corpus import signature


class SignatureCompatibilityTest(unittest.TestCase):
    def test_legacy_bit_order(self):
        for mode in ('RGB', 'L'):
            for size in ((9, 8), (160, 240), (240, 160)):
                im = Image.new(mode, size)
                for y in range(size[1]):
                    for x in range(size[0]):
                        v = (x*19+y*37+x*y)%256
                        im.putpixel((x,y), (v,255-v,v//2) if mode=='RGB' else v)
                gray = im.convert('L').resize((9,8),Image.Resampling.LANCZOS)
                expected = sum((gray.getpixel((x,y)) > gray.getpixel((x+1,y))) << (y*8+x)
                               for y in range(8) for x in range(8))
                self.assertEqual(signature(im),expected)
