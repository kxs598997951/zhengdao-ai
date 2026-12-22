import tempfile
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
                self.assertEqual(jobs.status()['status'],'candidate_unverified')
                jobs.start(root/'db',dict(req,name='round-2',previous='round-1'))
                self.assertIn('generation_parent',(jobs.root/'round-2'/'request.json').read_text())
