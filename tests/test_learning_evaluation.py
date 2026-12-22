import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zhengdao.learning_evaluation import evaluate_job


class EvaluationTest(unittest.TestCase):
    def test_generation_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'one'; folder.mkdir()
            (folder/'request.json').write_text(json.dumps(dict(corpus=str(root/'corpus'),vision_base=str(root/'base'))))
            cases=root/'cases.json'; cases.write_text('[]')
            jobs=SimpleNamespace(root=root,models=root/'models',names=lambda:['one'],status=lambda n:{'status':'candidate_unverified'})
            inv=Mock(return_value={'rows':[]}); run=Mock(return_value={'screen_passed':False}); compare=Mock(); worker=Mock()
            modules={'zhengdao.generalization':SimpleNamespace(inventory=inv),'zhengdao.external_inference':SimpleNamespace(run=run),'zhengdao.generation_comparison':SimpleNamespace(compare=compare),'zhengdao.local_engines':SimpleNamespace(ManagedVision=worker)}
            req=dict(name='one',kind='generation',external_root=str(root),cases=str(cases),reviewer_binary='bin',reviewer_model='model',reviewer_projection='proj',reviewer_source='b',evaluated_source='a')
            with patch.dict(sys.modules,modules):
                result=evaluate_job(jobs,req)
                self.assertFalse(result['screen_passed']); self.assertFalse(result['approved_for_activation'])
                compare.assert_called_once(); run.assert_called_once()
                with self.assertRaises(FileExistsError): evaluate_job(jobs,req)
