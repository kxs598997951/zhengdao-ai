import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zhengdao.learning_run import commands, run


class RunTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); root=Path(t.name)
        self.c=root/'corpus'; self.m=root/'models'; self.v=root/'base'; self.o=root/'out'
        for p in (self.c/'vision',self.c/'generation'/'train'/'a',self.c/'generation'/'holdout'/'b',self.m/'sdxl'/'unet',self.v): p.mkdir(parents=True)
        for p in (self.c/'vision'/'dataset.jsonl',self.c/'generation'/'train'/'a'/'edit.json',self.c/'generation'/'holdout'/'b'/'edit.json',self.m/'sdxl'/'unet'/'a.fp16.safetensors',self.v/'config.json',self.v/'a.safetensors'): p.touch()
        from zhengdao.learning_corpus import files
        (self.c/'manifest.json').write_text(json.dumps(dict(settings=dict(side=768),files=files(self.c))))
    def test_commands(self):
        v,g=commands(self.c,self.m,self.v,self.o,epochs=2,nf4=True)
        self.assertIn('--nf4',v); self.assertEqual(g[g.index('--side')+1],'768'); self.assertEqual(v[v.index('--epochs')+1],'2')
        self.assertNotIn('--nf4',commands(self.c,self.m,self.v,self.o)[0])
    def test_sequential(self):
        calls=[]
        def runner(cmd,check):
            calls.append(cmd[2]); p=Path(cmd[cmd.index('--output')+1]); p.mkdir()
            (p/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True})))
        self.assertEqual(run(self.c,self.m,self.v,self.o,runner=runner)['status'],'candidate_unverified')
        self.assertEqual(calls,['zhengdao.vision_learning','zhengdao.train'])
    def test_failure_stops(self):
        calls=[]
        def runner(cmd,check):
            calls.append(cmd); raise RuntimeError('resource failure')
        with self.assertRaises(RuntimeError): run(self.c,self.m,self.v,self.o,runner=runner)
        self.assertEqual(len(calls),1)
    def test_mutation(self):
        (self.c/'vision'/'dataset.jsonl').write_text('changed')
        with self.assertRaises(ValueError): commands(self.c,self.m,self.v,self.o)
