from approval_fixture import comprehensive
import json
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from zhengdao.vision_registry import ModelVersions
from zhengdao.vision_validation import base_snapshot, adapter_snapshot
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import WEIGHT


class VisionRegistryTest(unittest.TestCase):
    def test_independent_versions_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(path, value):
                path.write_text(json.dumps(value))
            base = root/'base'; base.mkdir()
            write(base/'config.json', {})
            save_file({'base':torch.ones(1)}, str(base/'model.safetensors'))
            versions = ModelVersions(root/'registry', base, base)
            gen = root/'gen'; gen.mkdir()
            save_file({'unet.a':torch.ones(1)}, str(gen/WEIGHT))
            sha = fingerprint(gen/WEIGHT)
            write(gen/'training.json',dict(status='candidate_unverified',base_snapshot=tree_snapshot(base),adapter_sha256=sha))
            write(gen/'report.json',dict(schema=1,adapter_sha256=sha,samples=25,reconstruction_screen_passed=True,semantic_review_required=True))
            full=comprehensive(root,gen,'generation',gen/'report.json',tree_snapshot(base),{WEIGHT:sha})
            versions.generation.approve('v1',gen,full,'reviewer','notes')
            versions.generation.activate('v1')
            def candidate(name, parent=None):
                a = root/name; a.mkdir()
                write(a/'adapter_config.json',{})
                save_file({'lora':torch.ones(2)},str(a/'adapter_model.safetensors'))
                binding = dict(base_snapshot=base_snapshot(base),adapter_snapshot=adapter_snapshot(a),data_snapshot={'manifest_sha256':'fixture'})
                write(a/'training.json',dict(binding,kind='qwen3-vl-lora',status='candidate_unverified',parent_snapshot=parent))
                write(a/'report.json',dict(binding,baseline_adapter_snapshot=parent,control_screen_passed=True,semantic_review_required=True,approved_for_activation=False,minimum_per_task=20))
                return a
            a=candidate('vision1'); b=candidate('vision2',adapter_snapshot(a))
            v=versions.vision
            with self.assertRaises(ValueError): v.activate('v1')
            full=comprehensive(root,a,'vision',a/'report.json',base_snapshot(base),adapter_snapshot(a))
            v.approve('v1',a,full,'reviewer','notes')
            self.assertEqual(versions.current(),dict(generation=gen,vision=None))
            v.activate('v1')
            report=b/'report.json'; original=json.loads(report.read_text())
            write(report,dict(original,baseline_adapter_snapshot=None))
            full=comprehensive(root,b,'vision',report,base_snapshot(base),adapter_snapshot(b),adapter_snapshot(a))
            with self.assertRaises(ValueError): v.approve('v2',b,full,'reviewer','notes')
            write(report,original)
            full=comprehensive(root,b,'vision',report,base_snapshot(base),adapter_snapshot(b),adapter_snapshot(a))
            v.approve('v2',b,full,'reviewer','notes'); v.activate('v2')
            self.assertEqual(versions.current(),dict(generation=gen,vision=b))
            write(b/'adapter_config.json',{'changed':True})
            with self.assertRaises(ValueError): versions.current()
            v.rollback(); self.assertEqual(versions.current(),dict(generation=gen,vision=a))
            v.rollback(); self.assertEqual(versions.current(),dict(generation=gen,vision=None))
