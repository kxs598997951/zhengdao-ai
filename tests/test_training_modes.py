import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from zhengdao.checkpoint import fingerprint
from zhengdao.learning_corpus import files
from zhengdao.learning_run import run


class TrainingModes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.c = root/'corpus'
        self.m = root/'models'
        self.v = root/'base'
        self.o = root/'output'
        for path in (self.c/'vision/dataset.jsonl', self.c/'generation/train/a/edit.json',
                     self.c/'generation/holdout/b/edit.json', self.m/'sdxl/unet/model.fp16.safetensors',
                     self.v/'config.json', self.v/'model.safetensors'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
        (self.c/'manifest.json').write_text(json.dumps(dict(settings={'side':768},files=files(self.c))))
        self.calls = []
        self.fail = set()

    def runner(self, cmd, check):
        folder = Path(cmd[cmd.index('--output')+1])
        self.calls.append(folder.name)
        if folder.name in self.fail:
            raise subprocess.CalledProcessError(1, cmd)
        folder.mkdir()
        key, name = ('weights_sha256','adapter_model.safetensors') if folder.name=='vision' else ('adapter_sha256','pytorch_lora_weights.safetensors')
        weight = folder/name
        weight.write_bytes(b'fixture candidate')
        (folder/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True},**{key:fingerprint(weight)})))

    def invoke(self, **kw):
        return run(self.c,self.m,self.v,self.o,runner=self.runner,**kw)

    def test_generation_only_no_vision(self):
        shutil.rmtree(self.v)
        result = run(self.c,self.m,None,self.o,runner=self.runner,mode='generation')
        self.assertEqual(self.calls,['generation'])
        self.assertNotIn('vision',result)
        run(self.c,self.m,None,self.o,runner=self.runner,mode='generation',resume=True)
        self.assertEqual(self.calls,['generation'])

    def test_vision_only_no_generation(self):
        shutil.rmtree(self.m/'sdxl')
        self.assertEqual(self.invoke(mode='vision')['status'],'candidate_unverified')
        self.assertEqual(self.calls,['vision'])

    def test_joint_vision_failure_then_resume(self):
        self.fail={'vision'}
        partial=self.invoke(mode='joint')
        self.assertEqual(partial['status'],'partial')
        self.assertEqual(set(partial['failed_models']),{'vision'})
        self.assertEqual(self.calls,['vision','generation'])
        self.fail.clear()
        final=self.invoke(mode='joint',resume=True)
        self.assertEqual(final['status'],'candidate_unverified')
        self.assertEqual(self.calls,['vision','generation','vision'])

    def test_joint_generation_failure_then_resume(self):
        self.fail={'generation'}
        self.assertEqual(self.invoke(mode='joint')['status'],'partial')
        self.fail.clear()
        self.assertEqual(self.invoke(mode='joint',resume=True)['status'],'candidate_unverified')
        self.assertEqual(self.calls,['vision','generation','generation'])

    def test_both_fail_then_resume(self):
        self.fail={'vision','generation'}
        self.assertEqual(self.invoke(mode='joint')['status'],'failed')
        self.assertFalse((self.o/'published.json').exists())
        self.fail.clear()
        self.assertEqual(self.invoke(mode='joint',resume=True)['status'],'candidate_unverified')

    def test_legacy_resume_keeps_identity(self):
        self.fail={'generation'}
        with self.assertRaises(subprocess.CalledProcessError): self.invoke()
        self.fail.clear()
        self.assertEqual(self.invoke(mode='joint',resume=True)['status'],'candidate_unverified')
        self.assertEqual(self.calls,['vision','generation','generation'])

    def test_tampered_candidate_blocks_resume(self):
        self.fail={'vision'}
        self.invoke(mode='joint')
        (self.o/'generation/pytorch_lora_weights.safetensors').write_bytes(b'tampered')
        self.fail.clear()
        with self.assertRaises(ValueError): self.invoke(mode='joint',resume=True)
        self.assertEqual(self.calls,['vision','generation'])

    def test_changed_mode_blocks_resume(self):
        self.invoke(mode='generation')
        with self.assertRaises(ValueError): self.invoke(mode='vision',resume=True)
        self.assertEqual(self.calls,['generation'])
