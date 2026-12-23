import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zhengdao.learning_versions import Versions
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import atomic_json


class VersionsTest(unittest.TestCase):
    def test_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            jobs=SimpleNamespace(root=root/'jobs',names=lambda:['one'],status=lambda n:{'status':'candidate_unverified'})
            output=jobs.root/'one'/'output'; candidate=output/'vision'; candidate.mkdir(parents=True)
            atomic_json(output/'job.json',{'mode':'vision'})
            weight=candidate/'adapter_model.safetensors'; weight.write_bytes(b'fixture')
            atomic_json(candidate/'training.json',dict(status='candidate_unverified',parameter_evidence={'changed':True},weights_sha256=fingerprint(weight)))
            atomic_json(output/'published.json',dict(job=fingerprint(output/'job.json'),models={'vision':tree_snapshot(candidate)}))
            versions=Versions(root,root/'models',jobs)
            registry=Mock(); versions.registry=Mock(return_value=registry)
            report=root/'report.json'; report.write_text('{"kind":"vision","screen_passed":false}')
            req=dict(name='one',kind='vision',report=str(report),version='v1',reviewer='human',notes='checked')
            self.assertFalse(versions.dispatch('report',req)['report']['screen_passed'])
            versions.dispatch('approve',req)
            registry.approve.assert_called_once_with('v1',jobs.root/'one'/'output'/'vision',report,'human','checked')
            self.assertTrue(versions.dispatch('activate',req)['restart_required'])
            registry.activate.assert_called_once_with('v1')
            versions.dispatch('rollback',req); registry.rollback.assert_called_once()
            with self.assertRaises(ValueError): versions.dispatch('approve',dict(req,name='../escape'))
            jobs.status=lambda n:{'status':'invalid'}
            with self.assertRaises(ValueError): versions.dispatch('approve',req)
