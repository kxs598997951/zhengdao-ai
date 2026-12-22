import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.batch_corpus import digest, signature
from zhengdao.generalization import inventory
from zhengdao.checkpoint import fingerprint
from zhengdao.evaluation_gate import evaluate, approve_evaluated


class GateTest(unittest.TestCase):
    def test_generation_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); corpus=root/'corpus'; images=corpus/'vision'/'images'; images.mkdir(parents=True)
            ext=root/'external'; ext.mkdir(); rng=np.random.default_rng(68)
            def photo(): return Image.fromarray(rng.integers(0,256,(160,180,3),dtype=np.uint8))
            original=photo(); d=digest(original); original.save(images/(d+'.png'))
            (corpus/'manifest.json').write_text(json.dumps({'photos':{d:{'dhash':signature(original)}}}))
            cases=[]
            for i in range(20):
                name=f'{i}.png'; photo().save(ext/name)
                cases.append(dict(id=str(i),group=str(i%2),scene='scene',subject='subject',intent='restore',question='restore',reviewer='fixture',path=name))
            snapshot=inventory(corpus,ext,cases)
            adapter=root/'adapter'; adapter.mkdir(); w=adapter/'pytorch_lora_weights.safetensors'; w.write_bytes(b'fixture'); sha=fingerprint(w)
            (adapter/'training.json').write_text(json.dumps(dict(status='candidate_unverified',adapter_sha256=sha)))
            primary=root/'primary.json'; primary.write_text(json.dumps(dict(adapter_sha256=sha,reconstruction_screen_passed=True)))
            bad=root/'bad.png'; good=root/'good.png'; photo().save(bad); photo().save(good)
            judge=lambda k,q,ims,a:dict(verdict='supported' if a==good else 'contradicted',reason='fixture')
            reviewer=dict(model_sha256='a'*64); hashes=['b'*64]
            args=(snapshot,corpus,ext,'generation',adapter,primary,judge,reviewer,hashes)
            report=root/'report.json'
            result=evaluate(*args,lambda r,p:(bad,good,True),report)
            self.assertTrue(result['screen_passed']); self.assertFalse(result['approved_for_activation'])
            class Registry:
                def approve(self,*args): self.args=args
            reg=Registry(); approve_evaluated(reg,'v1',adapter,report,'human','notes'); self.assertEqual(reg.args[0],'v1')
            failed=root/'failed.json'; evaluate(*args,lambda r,p:(good,bad,True),failed)
            with self.assertRaises(ValueError): approve_evaluated(reg,'v2',adapter,failed,'human','notes')
            with self.assertRaises(ValueError): evaluate(*args[:-1],['a'*64],lambda r,p:(bad,good,True),root/'same.json')
            w.write_bytes(b'changed')
            with self.assertRaises(ValueError): approve_evaluated(reg,'v2',adapter,report,'human','notes')
