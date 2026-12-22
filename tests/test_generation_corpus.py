import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.batch_labels import annotate
from zhengdao.label_review import listing, confirm
from zhengdao.photo_labels import FIELDS
from zhengdao.learning_corpus import prepare
from zhengdao.generation_alignment import aligned_crop
from zhengdao.generation_condition import condition
from zhengdao.generation_objective import inpaint_loss
from zhengdao.training_schedule import LatentCache


class GenerationCorpusTest(unittest.TestCase):
    def test_mixed_corpus_to_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'photos'; root.mkdir(); db=Path(tmp)/'db'
            rng=np.random.default_rng(61)
            for i,(h,w) in enumerate([(180,320),(320,180),(256,256),(200,400),(400,200),(192,288)]):
                a=rng.integers(0,256,(h,w,3),dtype=np.uint8)
                Image.fromarray(a).save(root/f'{i}.png')
            (root/'copy.png').write_bytes((root/'0.png').read_bytes())
            batch=ingest(root,db)['batch']
            annotate(db,batch,lambda im,q:dict({k:'证据' for k in FIELDS},primary='风光',tags=''),'v1')
            rows=listing(db,batch,'v1')['items']
            confirm(db,batch,'v1',[dict(digest=r['digest'],revision=0,fields={'primary':'风光'}) for r in rows])
            out=Path(tmp)/'corpus'; self.assertEqual(prepare(db,out,variants=3)['photos'],6)
            def encode(x):
                z=torch.nn.functional.avg_pool2d(x.mean(1,keepdim=True),8).repeat(1,4,1,1)
                return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda:z))
            pipe=SimpleNamespace(vae=SimpleNamespace(encode=encode,config=SimpleNamespace(scaling_factor=.5)),encode_prompt=lambda **kw:(torch.ones(1,2,8),None,torch.ones(1,4),None))
            seen={}; counts={}
            for split in ('train','holdout'):
                cache=LatentCache(Path(tmp)/split); seen[split]=set()
                for folder in sorted((out/'generation'/split).iterdir()):
                    record=json.loads((folder/'edit.json').read_text())
                    seen[split].add(record['source_digest'])
                    with Image.open(folder/'source.png') as im: source=np.array(im)
                    with Image.open(folder/'target.png') as im: target=np.array(im)
                    with Image.open(folder/'mask.png') as im: mask=np.array(im)>0
                    self.assertTrue(np.array_equal(source[~mask],target[~mask]))
                    self.assertFalse(source[mask].any())
                    sample=condition(pipe,(record['attempts'][0]['prompt'],*aligned_crop(source,target,mask,128)),'cpu')
                    cache.append(sample)
                    self.assertTrue(all(torch.equal(a,b) for a,b in zip(sample,cache[len(cache)-1])))
                    scheduler=SimpleNamespace(add_noise=lambda x,n,t:x+n)
                    model=lambda x,t,**kw:SimpleNamespace(sample=x[:,:4]*0)
                    loss=inpaint_loss(model,scheduler,cache[len(cache)-1],torch.ones_like(sample[0]),torch.tensor([1]))
                    self.assertEqual(loss.item(),1.)
                counts[split]=len(cache)
            self.assertFalse(seen['train'] & seen['holdout'])
            self.assertEqual(sum(counts.values()),18)
            self.assertTrue(all(counts.values()))
            print('samples:',counts)
