import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.batch_corpus import digest, signature
from zhengdao.generalization import inventory, verify


class GeneralizationTest(unittest.TestCase):
    def test_external_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); corpus=root/'corpus'; images=corpus/'vision'/'images'; images.mkdir(parents=True)
            external=root/'external'; external.mkdir()
            rng=np.random.default_rng(67)
            def photo(): return Image.fromarray(rng.integers(0,256,(160,180,3),dtype=np.uint8))
            original=photo(); d=digest(original); original.save(images/(d+'.png'))
            (corpus/'manifest.json').write_text(json.dumps({'photos':{d:{'dhash':signature(original),'split':'train'}}}))
            cases=[]
            for i in range(2):
                name=f'{i}.png'; photo().save(external/name)
                cases.append(dict(id=str(i),group=str(i),scene='scene',subject='subject',intent='restore',question='describe',reviewer='fixture',path=name))
            snapshot=inventory(corpus,external,cases,minimum=2)
            self.assertEqual(verify(snapshot,corpus,external),snapshot)
            self.assertFalse(snapshot['semantic_novelty_verified'])
            self.assertFalse(snapshot['approved_for_activation'])
            with self.assertRaises(ValueError): inventory(corpus,external,[cases[0],cases[0]],minimum=2)
            original.resize((360,320)).save(external/'0.png')
            with self.assertRaises(ValueError): inventory(corpus,external,cases,minimum=2)
            photo().save(external/'0.png')
            with self.assertRaises(ValueError): verify(snapshot,corpus,external)
            original.save(external/'0.png')
            with self.assertRaises(ValueError): inventory(corpus,external,cases,minimum=2)
