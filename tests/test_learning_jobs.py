import tempfile
import json
import torch
from safetensors.torch import save_file
from zhengdao.checkpoint import fingerprint
import unittest
from pathlib import Path
from unittest.mock import patch
from zhengdao.learning_jobs import Jobs


class JobTest(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=root/'base'; base.mkdir()
            (base/'config.json').write_text('{}'); (base/'model.safetensors').write_bytes(b'fixture')
            jobs=Jobs(root,root/'models')
            with patch('zhengdao.learning_jobs.subprocess.Popen') as launch:
                launch.return_value.poll.return_value=None
                req=dict(name='round-1',vision_base=str(base))
                self.assertEqual(jobs.start(root/'db',req)['status'],'running')
                with self.assertRaises(ValueError): jobs.start(root/'db',req)
                with self.assertRaises(ValueError): jobs.status('../escape')
                folder=jobs.root/'round-1'
                (folder/'train.log').write_text('step 1 loss 0.5')
                self.assertIn('loss 0.5',jobs.status()['log'])
                launch.return_value.poll.return_value=1
                self.assertEqual(jobs.status()['status'],'failed')
                self.assertEqual(Jobs(root,root/'models').status('round-1')['status'],'unknown')
                (folder/'result.json').write_text('{}')
                self.assertEqual(jobs.status()['status'],'invalid')
                self.assertEqual(jobs.status(verify=False)['status'],'published_unchecked')
                with self.assertRaises(ValueError): jobs.start(root/'db',dict(req,name='round-2',previous='round-1'))
                output=folder/'output'; output.mkdir()
                (output/'job.json').write_text('{}')
                for kind,weight,key in [('vision','adapter_model.safetensors','weights_sha256'),('generation','pytorch_lora_weights.safetensors','adapter_sha256')]:
                    candidate=output/kind; candidate.mkdir()
                    save_file({'fixture':torch.ones(1)},str(candidate/weight))
                    (candidate/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True},**{key:fingerprint(candidate/weight)})))
                self.assertEqual(jobs.status()['status'],'candidate_unverified')
                jobs.start(root/'db',dict(req,name='round-2',previous='round-1'))
                self.assertIn('generation_parent',(jobs.root/'round-2'/'request.json').read_text())
