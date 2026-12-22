import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.external_inference import generation_pairs, reviewer_binding


class ExternalInferenceTest(unittest.TestCase):
    def test_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); Image.new('RGB',(150,160),(80,90,100)).save(root/'a.png')
            calls=[]
            class Engine:
                def __init__(self,base,weight): self.weight=weight; self.policies=['full']
                def generate(self,src,mask,prompt,negative,seed):
                    calls.append((src.copy(),mask.copy(),prompt,seed))
                    return np.full_like(src,100 if self.weight else 20)
            a,b,ok=generation_pairs(root,root/'candidate',None,[dict(id='a',path='a.png')],root,root/'out',Engine)['a']
            self.assertTrue(ok); self.assertEqual(calls[0][2:],calls[1][2:]); np.testing.assert_array_equal(calls[0][0],calls[1][0]); np.testing.assert_array_equal(calls[0][1],calls[1][1])
            with Image.open(a) as im: self.assertEqual(im.getpixel((0,0)),(80,90,100))
            with Image.open(b) as im: self.assertEqual(im.getpixel((75,80)),(100,100,100))
    def test_reviewer(self):
        from zhengdao.model_identity import file_digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/'model'; proj=root/'proj'; model.write_bytes(b'model'); proj.write_bytes(b'proj')
            worker=type('Worker',(),dict(model=model,mmproj=proj))()
            binding=dict(base={'a':'b'*64},current={},parent=None)
            identity,_=reviewer_binding(worker,'source-b','source-a',binding)
            self.assertEqual(identity['model_sha256'],file_digest(model))
            with self.assertRaises(ValueError): reviewer_binding(worker,'source-a','SOURCE-A',binding)
            binding['base']['a']=file_digest(model)
            with self.assertRaises(ValueError): reviewer_binding(worker,'source-b','source-a',binding)
