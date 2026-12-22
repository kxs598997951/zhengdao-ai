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

    def test_resume_revalidates_corpus_before_dispatch(self):
        from zhengdao.learning_jobs import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'jobs'/'round'; folder.mkdir(parents=True)
            corpus=folder/'corpus'; corpus.mkdir(); models=root/'models'; models.mkdir()
            config=dict(corpus=str(corpus),models=str(models),vision_base=str(root/'base'),output=str(folder/'output'),audit_config={'old':'unavailable'})
            (folder/'request.json').write_text(json.dumps(config))
            with patch('zhengdao.vision_learning.load_dataset',side_effect=ValueError('invalid corpus')) as validate, patch('zhengdao.learning_run.run') as run, patch('zhengdao.learning_audit_config.build') as build:
                with self.assertRaisesRegex(ValueError,'invalid corpus'): main(folder)
                validate.assert_called_once_with(corpus/'vision'/'dataset.jsonl')
                run.assert_not_called(); build.assert_not_called()
                self.assertFalse((folder/'result.json').exists())
            with patch('zhengdao.vision_learning.load_dataset'), patch('zhengdao.learning_run.run',return_value={'status':'candidate_unverified'}) as run, patch('zhengdao.learning_audit_config.build') as build:
                main(folder)
                run.assert_called_once(); build.assert_not_called()
                self.assertTrue((folder/'result.json').exists())
