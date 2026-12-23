import json, tempfile, unittest
from pathlib import Path
import torch
from zhengdao.learning_run import run, commands
from zhengdao.learning_corpus import files
from zhengdao.checkpoint import Checkpoint, fingerprint
from zhengdao.accumulation import windows, updates

class Integration(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); root=Path(t.name)
        self.c=root/'corpus'; self.m=root/'models'; self.v=root/'base'; self.o=root/'out'
        for p in (self.c/'vision',self.c/'generation'/'train'/'a',self.c/'generation'/'holdout'/'b',self.m/'sdxl'/'unet',self.v): p.mkdir(parents=True)
        for p in (self.c/'vision'/'dataset.jsonl',self.c/'generation'/'train'/'a'/'edit.json',self.c/'generation'/'holdout'/'b'/'edit.json',self.m/'sdxl'/'unet'/'a.fp16.safetensors',self.v/'config.json',self.v/'a.safetensors'): p.touch()
        (self.c/'manifest.json').write_text(json.dumps(dict(settings=dict(side=768),files=files(self.c))))
        self.calls=[]
    def runner(self,cmd,check):
        self.calls.append(cmd[2]); p=Path(cmd[cmd.index('--output')+1]); p.mkdir()
        vision=p.name=='vision'; w=p/('adapter_model.safetensors' if vision else 'pytorch_lora_weights.safetensors'); w.write_bytes(b'test candidate')
        (p/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True},**{('weights_sha256' if vision else 'adapter_sha256'):fingerprint(w)})))
    def invoke(self,**kw): return run(self.c,self.m,self.v,self.o,**kw)
    def interrupt(self):
        def fail(cmd,check):
            if cmd[2]=='zhengdao.train': raise RuntimeError('simulated interruption')
            self.runner(cmd,check)
        with self.assertRaises(RuntimeError): self.invoke(runner=fail)
    def test_resume(self):
        self.interrupt(); self.invoke(runner=self.runner,resume=True)
        self.assertEqual(self.calls,['zhengdao.vision_learning','zhengdao.train'])
    def test_corrupt_candidate(self):
        self.interrupt(); (self.o/'vision'/'adapter_model.safetensors').write_bytes(b'bad')
        with self.assertRaises(ValueError): self.invoke(runner=self.runner,resume=True)
        self.assertEqual(len(self.calls),1)
    def test_resume_rejects_replaced_candidate_and_digest(self):
        self.interrupt()
        folder=self.o/'vision'; weight=folder/'adapter_model.safetensors'
        weight.write_bytes(b'replacement')
        meta=folder/'training.json'; record=json.loads(meta.read_text())
        record['weights_sha256']=fingerprint(weight)
        meta.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'恢复时候选'): self.invoke(runner=self.runner,resume=True)
        self.assertEqual(len(self.calls),1)
    def test_resume_rejects_missing_receipt(self):
        self.interrupt(); (self.o/'published.json').unlink()
        with self.assertRaisesRegex(ValueError,'缺少发布记录'): self.invoke(runner=self.runner,resume=True)
        self.assertEqual(len(self.calls),1)
    def test_resume_rejects_wrong_job_receipt(self):
        self.interrupt(); p=self.o/'published.json'; record=json.loads(p.read_text()); record['job']='other'; p.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'任务不匹配'): self.invoke(runner=self.runner,resume=True)
        self.assertEqual(len(self.calls),1)
    def test_changed_base(self):
        self.interrupt(); (self.v/'a.safetensors').write_bytes(b'bad')
        with self.assertRaises(ValueError): self.invoke(runner=self.runner,resume=True)
    def test_changed_corpus(self):
        self.interrupt(); (self.c/'vision'/'dataset.jsonl').write_text('changed')
        with self.assertRaises(ValueError): self.invoke(runner=self.runner,resume=True)
    def test_changed_settings(self):
        self.interrupt()
        with self.assertRaises(ValueError): self.invoke(runner=self.runner,resume=True,accumulation=8)
    def test_mutation_between_stages(self):
        def mutate(cmd,check):
            self.runner(cmd,check)
            (self.v/'a.safetensors').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.invoke(runner=mutate)
        self.assertEqual(self.calls,['zhengdao.vision_learning'])
    def test_mutation_during_final_stage(self):
        def mutate(cmd,check):
            self.runner(cmd,check)
            if cmd[2]=='zhengdao.train':
                (self.v/'a.safetensors').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.invoke(runner=mutate)
        self.assertEqual(len(self.calls),2)
    def test_final_stage_corrupts_first_candidate(self):
        def mutate(cmd,check):
            self.runner(cmd,check)
            if cmd[2]=='zhengdao.train':
                (self.o/'vision'/'adapter_model.safetensors').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.invoke(runner=mutate)
        self.assertEqual(len(self.calls),2)
    def test_final_stage_replaces_candidate_and_matching_digest(self):
        def mutate(cmd,check):
            self.runner(cmd,check)
            if cmd[2]=='zhengdao.train':
                folder=self.o/'vision'; weight=folder/'adapter_model.safetensors'
                weight.write_bytes(b'replacement')
                meta=folder/'training.json'; record=json.loads(meta.read_text())
                record['weights_sha256']=fingerprint(weight)
                meta.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'发布后发生变化'): self.invoke(runner=mutate)
        self.assertEqual(len(self.calls),2)
    def test_final_stage_changes_candidate_config(self):
        def mutate(cmd,check):
            self.runner(cmd,check)
            if cmd[2]=='zhengdao.train':
                (self.o/'vision'/'adapter_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'发布后发生变化'): self.invoke(runner=mutate)
    def test_generation_without_vision_weights(self):
        import shutil
        shutil.rmtree(self.v)
        result=run(self.c,self.m,None,self.o,mode='generation',runner=self.runner)
        self.assertEqual(self.calls,['zhengdao.train'])
        self.assertNotIn('vision',result)
        run(self.c,self.m,None,self.o,mode='generation',runner=self.runner,resume=True)
        self.assertEqual(len(self.calls),1)

    def test_vision_without_generation_weights(self):
        import shutil
        shutil.rmtree(self.m/'sdxl')
        result=self.invoke(mode='vision',runner=self.runner)
        self.assertEqual(self.calls,['zhengdao.vision_learning'])
        self.assertNotIn('generation',result)

    def test_joint_failure_isolation_and_resume(self):
        import subprocess
        def fail_vision(cmd,check):
            if cmd[2]=='zhengdao.vision_learning':
                raise subprocess.CalledProcessError(1,cmd)
            self.runner(cmd,check)
        result=self.invoke(mode='joint',runner=fail_vision)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(set(result['failed_models']),{'vision'})
        self.assertEqual(self.calls,['zhengdao.train'])
        final=self.invoke(mode='joint',runner=self.runner,resume=True)
        self.assertEqual(final['status'],'candidate_unverified')
        self.assertEqual(self.calls,['zhengdao.train','zhengdao.vision_learning'])

    def test_resolution(self):
        v,g=commands(self.c,self.m,self.v,self.o)
        self.assertEqual(g[g.index('--side')+1],'768'); self.assertEqual(v[v.index('--accumulation')+1],'4')
    def test_real_checkpoint(self):
        torch.manual_seed(1); m=torch.nn.Linear(2,1); opt=torch.optim.AdamW(m.parameters()); cp=Checkpoint(self.o/'resume.safetensors',{'accumulation':4},2,1)
        x=torch.ones(1,2); m(x).square().mean().backward(); opt.step(); cp.save(m,opt,[1.0]); expected=m(x).detach().clone()
        m2=torch.nn.Linear(2,1); opt2=torch.optim.AdamW(m2.parameters()); self.assertEqual(cp.restore(m2,opt2),[1.0]); torch.testing.assert_close(m2(x),expected)
        for model,optimizer in [(m,opt),(m2,opt2)]:
            optimizer.zero_grad(); model(x).square().mean().backward(); optimizer.step()
        torch.testing.assert_close(m(x),m2(x))
        with self.assertRaises(ValueError): Checkpoint(cp.path,{'accumulation':8},2).restore(m2,opt2)
    def test_accumulation(self):
        self.assertEqual(list(windows(range(5),4)),[(0,1,2,3),(4,)])
        self.assertEqual(updates(5,4),2)
        torch.manual_seed(2); m=torch.nn.Linear(2,1); n=torch.nn.Linear(2,1); n.load_state_dict(m.state_dict()); x=torch.randn(5,2)
        m(x).square().mean().backward()
        for row in x: (n(row).square().mean()/5).backward()
        for a,b in zip(m.parameters(),n.parameters()): torch.testing.assert_close(a.grad,b.grad)
if __name__=='__main__': unittest.main()
