import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from zhengdao.checkpoint import fingerprint, tree_snapshot, pair_snapshot
from zhengdao.generation_comparison import compare, WEIGHT


class ComparisonTest(unittest.TestCase):
    def test_paired_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=root/'base'; base.mkdir(); (base/'model.safetensors').write_bytes(b'base')
            adapter=root/'adapter'; adapter.mkdir(); (adapter/WEIGHT).write_bytes(b'candidate')
            corpus=root/'corpus'; calls=[]
            for split, values in [('train',[10]),('holdout',[80,90])]:
                for i,value in enumerate(values):
                    folder=corpus/split/str(i); folder.mkdir(parents=True)
                    target=np.full((16,16,3),value,np.uint8); mask=np.zeros((16,16),np.uint8); mask[4:12,4:12]=255
                    source=target.copy(); source[mask>0]=0
                    for name,im in [('source',source),('target',target),('mask',mask)]: Image.fromarray(im).save(folder/(name+'.png'))
                    (folder/'edit.json').write_text(json.dumps(dict(group=str(i),selected=0,attempts=[dict(prompt='restore')])))
            history={s:sorted({json.dumps(r,sort_keys=True) for r in pair_snapshot(sorted((corpus/s).glob('*/')))}) for s in ('train','holdout')}
            (adapter/'training.json').write_text(json.dumps(dict(status='candidate_unverified',base_snapshot=tree_snapshot(base),replay_snapshot=history,adapter_sha256=fingerprint(adapter/WEIGHT),parent_snapshot=None)))
            class Engine:
                def __init__(self,base,weights): self.weights=weights; self.policies=['full']
                def generate(self,source,mask,prompt,negative,seed):
                    calls.append((seed,prompt)); return np.full_like(source,85 if self.weights else 0)
            report=compare(base,corpus,adapter,root/'out',minimum=2,factory=Engine)
            self.assertTrue(report['reconstruction_screen_passed']); self.assertFalse(report['approved_for_activation'])
            self.assertEqual(calls[:2],calls[2:]); self.assertEqual(report['candidate_mae'],5)
            with Image.open(root/'out/candidate/0.png') as im: self.assertEqual(np.array(im)[0,0,0],80)
            class Mismatch(Engine):
                def __init__(self,base,weights): super().__init__(base,weights); self.policies=['compact' if weights else 'full']
            self.assertFalse(compare(base,corpus,adapter,root/'other',minimum=2,factory=Mismatch)['reconstruction_screen_passed'])
            (adapter/WEIGHT).write_bytes(b'changed')
            with self.assertRaises(ValueError): compare(base,corpus,adapter,root/'bad',factory=Engine)
