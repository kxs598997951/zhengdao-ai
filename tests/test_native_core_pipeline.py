"""Direct image workflow regression, without the legacy browser bridge."""
import io
import unittest
import numpy as np
from PIL import Image
from zhengdao.core import Frame, compose, encode, interpret, load_image, perform, png, select_box


def scene(w=400,h=260):
    y,x=np.indices((h,w))
    truth=np.stack([80+x*45/w+y*30/h,100+y*40/h,125+x*54/w],axis=-1).astype(np.uint8)
    mask=((x-w*.52)**2+(y-h*.52)**2)<(h*.105)**2
    img=truth.copy();img[mask]=(242,34,18)
    return img,mask,truth


class NativeCore(unittest.TestCase):
    def setUp(self): self.img,self.mask,self.truth=scene()

    def unchanged(self,a,b,mask): self.assertFalse(np.any(a[~mask]!=b[~mask]))

    def test_remove_large_and_lossless(self):
        rgb,m,_=scene(6048,4032)
        edited=perform(Frame(rgb),"remove",m,feather=2)
        self.assertEqual(edited.rgb.shape,rgb.shape)
        self.unchanged(rgb,edited.rgb,m)
        self.assertTrue(np.any(edited.rgb[m]!=rgb[m]))
        decoded=load_image(encode(edited,"png"))
        np.testing.assert_array_equal(decoded.rgb,edited.rgb)
        self.assertEqual(load_image(encode(edited,"jpg")).rgb.shape,rgb.shape)

    def test_clone_exact_source(self):
        b=perform(Frame(self.img),"clone",self.mask,offset=(87,3))
        sy,sx=np.nonzero(self.mask)
        np.testing.assert_array_equal(b.rgb[self.mask],self.img[sy+3,sx+87])
        self.unchanged(self.img,b.rgb,self.mask)
        with self.assertRaises(ValueError):
            perform(Frame(self.img),"clone",self.mask,offset=(999,2))

    def test_segmentation_and_style(self):
        b=select_box(Frame(self.img),[165,90,250,180])
        self.assertGreater((self.mask&b).sum()/(self.mask|b).sum(),.9)
        changed=(self.img.astype(np.int16)+9).clip(0,255).astype(np.uint8)
        b=compose(self.img,changed,self.mask,match=True)
        np.testing.assert_array_equal(b,self.img)

    def test_expand_canvas_and_original_pixel_guard(self):
        class Engine:
            def generate(self,img,_,__):return np.full_like(img,17)
        b=perform(Frame(self.img),"outpaint",padding=[21,13,23,7],backend=Engine())
        self.assertEqual(b.rgb.shape,(280,444,3))
        np.testing.assert_array_equal(b.rgb[13:273,21:421],self.img)
        self.assertTrue((b.rgb[0]==17).all())
        with self.assertRaises(ValueError):
            perform(Frame(self.img),"outpaint",padding=[4,0,0,0])

    def test_orientation_and_transparency(self):
        stream=io.BytesIO(); exif=Image.Exif();exif[274]=6
        Image.fromarray(self.img).save(stream,format="JPEG",exif=exif)
        self.assertEqual(load_image(stream.getvalue()).rgb.shape[:2],(400,260))
        with self.assertRaises(ValueError):
            load_image(png(np.zeros((15,15,4),np.uint8)))

    def test_chinese_requires_semantic_resolution(self):
        self.assertIsNone(interpret("去掉草坪上的纸屑，保留人物")["mode"])
        self.assertIsNone(interpret("保留人物，先去掉杂物再扩图")["mode"])
