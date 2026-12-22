import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.batch_corpus import digest, signature
from zhengdao.generalization import inventory, verify
from zhengdao.external_inference import generation_pairs


class EditTest(unittest.TestCase):
    def test_remove_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); corpus=root/'corpus'; imgs=corpus/'vision'/'images'; imgs.mkdir(parents=True)
            ext=root/'external'; ext.mkdir(); rng=np.random.default_rng(88)
            def photo(): return Image.fromarray(rng.integers(0,256,(160,180,3),dtype=np.uint8))
            im=photo(); d=digest(im); im.save(imgs/(d+'.png'))
            (corpus/'manifest.json').write_text(json.dumps({'photos':{d:{'dhash':signature(im)}}}))
            mask=np.zeros((160,180),np.uint8); mask[10:30,20:40]=255; Image.fromarray(mask).save(ext/'mask.png')
            cases=[]
            for i,intent in enumerate(('remove','fill')):
                photo().save(ext/f'{i}.png')
                cases.append(dict(id=str(i),group=str(i),scene='scene',subject='subject',intent=intent,question=intent,reviewer='fixture',path=f'{i}.png',mask='mask.png',prompt=intent))
            snap=inventory(corpus,ext,cases,minimum=2); verify(snap,corpus,ext)
            calls=[]
            class Engine:
                def __init__(self,base,weight): self.policies=['full']
                def generate(self,src,matte,prompt,negative,seed):
                    np.testing.assert_array_equal(matte,mask==255); calls.append((prompt,seed)); return np.full_like(src,123)
            pairs=generation_pairs(root,root/'candidate',None,snap['rows'],ext,root/'out',Engine)
            self.assertEqual([x[0] for x in calls],['remove','remove','fill','fill'])
            self.assertTrue(all(x[2] for x in pairs.values()))
            with Image.open(ext/'0.png') as original, Image.open(pairs['0'][1]) as edited:
                np.testing.assert_array_equal(np.array(original)[mask==0],np.array(edited)[mask==0])
            mask[40:50,40:50]=255; Image.fromarray(mask).save(ext/'mask.png')
            with self.assertRaises(ValueError): verify(snap,corpus,ext)
