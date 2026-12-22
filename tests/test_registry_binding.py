from approval_fixture import comprehensive
import json
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import Registry, WEIGHT
from zhengdao.registry_binding import resolve_generation


class BindingTest(unittest.TestCase):
    def test_selection_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); models=root/'models'; base=models/'sdxl'; base.mkdir(parents=True)
            save_file({'base':torch.ones(1)},str(base/'model.safetensors'))
            data=root/'data'; adapter=root/'v1'; adapter.mkdir()
            save_file({'unet.a':torch.ones(2)},str(adapter/WEIGHT))
            meta=adapter/'training.json'; report=adapter/'report.json'
            weight=fingerprint(adapter/WEIGHT)
            meta.write_text(json.dumps(dict(status='candidate_unverified',base_snapshot=tree_snapshot(base),adapter_sha256=weight)))
            report.write_text(json.dumps(dict(schema=1,adapter_sha256=weight,samples=25,reconstruction_screen_passed=True,semantic_review_required=True)))
            reg=Registry(data/'generation_registry.json',base)
            self.assertEqual(resolve_generation(data,models,True),(None,data/'experimental-vision'))
            with self.assertRaises(ValueError): reg.approve('legacy',adapter,report,'reviewer','notes')
            full=comprehensive(root,adapter,'generation',report,tree_snapshot(base),{WEIGHT:weight})
            reg.approve('v1',adapter,full,'reviewer','notes')
            self.assertIsNone(reg.current())
            reg.activate('v1')
            self.assertEqual(resolve_generation(data,models,True),(adapter,data/'experimental-vision'))
            self.assertEqual(resolve_generation(data,models,False),(adapter,data))
            save_file({'unet.a':torch.zeros(2)},str(adapter/WEIGHT))
            result=json.loads(report.read_text()); result['adapter_sha256']=fingerprint(adapter/WEIGHT); report.write_text(json.dumps(result))
            with self.assertRaises(ValueError): reg.approve('v2',adapter,full,'reviewer','notes')
            with self.assertRaises(ValueError): resolve_generation(data,models,True)
            reg.rollback(); self.assertIsNone(reg.current())
