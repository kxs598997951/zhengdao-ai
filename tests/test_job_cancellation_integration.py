import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from zhengdao.evaluation_jobs import Evaluations, save
from zhengdao.job_guard import lease, occupied
from zhengdao.learning_jobs import Jobs
from zhengdao.native_actions import NativeActions
from zhengdao.process_tree import spawn_options, stop_tree


class JobCancellationIntegration(unittest.TestCase):
    def test_training_and_evaluation_cancel_preserve_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = Jobs(root, root/'models')
            evaluations = Evaluations(jobs)
            api = NativeActions(None, jobs, evaluations, None, lease=lease, release=lambda: None)
            folder = jobs.root/'round'
            folder.mkdir(parents=True)
            (folder/'request.json').write_text('{}')
            checkpoint = folder/'checkpoint'
            checkpoint.write_bytes(b'keep')
            code = ('from zhengdao.job_guard import lease; import sys,time;\n'
                    'with lease(sys.argv[1]):\n print("ready",flush=True); time.sleep(60)')
            def worker():
                child = subprocess.Popen([sys.executable, '-u', '-c', code, str(jobs.lock)],
                                         stdout=subprocess.PIPE, text=True, **spawn_options())
                self.addCleanup(child.stdout.close)
                self.addCleanup(stop_tree, child)
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                self.assertTrue(occupied(jobs.lock))
                return child
            jobs.job = 'round'
            (jobs.root/'active.json').write_text('{"name":"round"}')
            jobs.process = worker()
            self.assertEqual(api.dispatch('cancel_training', {})['status'], 'cancelled')
            self.assertFalse(occupied(jobs.lock))
            self.assertEqual(checkpoint.read_bytes(), b'keep')
            ident = 'a'*32
            attempt = evaluations.root/ident
            attempt.mkdir(parents=True)
            save(attempt/'request.json', {})
            save(attempt/'state.json', {'status': 'running'})
            evidence = attempt/'evidence'
            evidence.write_bytes(b'keep')
            evaluations.current = ident
            evaluations.process = worker()
            self.assertEqual(Jobs(root, root/'models').status('round')['status'], 'cancelled')
            self.assertEqual(api.dispatch('cancel_evaluation', {})['status'], 'interrupted')
            self.assertFalse(occupied(jobs.lock))
            self.assertEqual(evidence.read_bytes(), b'keep')
            self.assertEqual(Jobs(root, root/'models').status('round')['status'], 'cancelled')
            with lease(jobs.lock):
                self.assertTrue(occupied(jobs.lock))
