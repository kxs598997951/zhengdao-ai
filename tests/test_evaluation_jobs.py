import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zhengdao.evaluation_jobs import Evaluations, run_attempt, read


class EvaluationJobsTest(unittest.TestCase):
    def test_failure_retry_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            jobs=SimpleNamespace(root=root/'jobs',models=root/'models',busy=lambda:False,names=lambda:['one'])
            service=Evaluations(jobs)
            with patch('zhengdao.evaluation_jobs.subprocess.Popen') as launch:
                launch.return_value.poll.return_value=None
                first=service.start(dict(name='one',kind='vision'))['id']
                with self.assertRaises(ValueError): service.start(dict(name='one',kind='vision'))
                folder=service.folder(first)
                def fail(config,dest):
                    dest.mkdir(); (dest/'partial').write_text('evidence'); raise ValueError('fixture failure')
                with self.assertRaises(ValueError): run_attempt(folder,fail)
                launch.return_value.poll.return_value=1
                self.assertEqual(service.status(first)['status'],'failed')
                second=service.start({},retry=first)['id']
                self.assertNotEqual(first,second)
                self.assertEqual(read(service.folder(second)/'request.json')['retry_of'],first)
                self.assertTrue((folder/'evidence'/'partial').is_file())
                run_attempt(service.folder(second),lambda c,d:dict(screen_passed=False))
                self.assertEqual(service.status(second)['status'],'completed')
                self.assertFalse(service.status(second)['result']['screen_passed'])
                self.assertEqual(Evaluations(jobs).status()['id'],second)
                with self.assertRaises(ValueError): service.folder('../escape')
