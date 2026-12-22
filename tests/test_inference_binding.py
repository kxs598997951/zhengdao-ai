import json
import tempfile
import unittest
from types import SimpleNamespace
from zhengdao.external_inference import reviewer_binding
from pathlib import Path
import torch
from safetensors.torch import save_file
from zhengdao.inference_binding import selection, learning_record
from zhengdao.vision_registry import ModelVersions
from zhengdao.vision_validation import base_snapshot, adapter_snapshot
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.model_registry import WEIGHT


class InferenceBindingTest(unittest.TestCase):
    def test_selection_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); models=root/'models'; base=models/'sdxl'; base.mkdir(parents=True)
            def write(p,v): p.write_text(json.dumps(v))
            write(base/'config.json',{}); save_file({'base':torch.ones(1)},str(base/'model.safetensors'))
            data=root/'data'; job=root/'job'; job.mkdir(); write(job/'job.json',{'corpus':'fixture'})
            self.assertEqual(learning_record(job)['models']['vision']['status'],'not_published')
            gen=job/'generation'; gen.mkdir(); save_file({'unet.a':torch.ones(1)},str(gen/WEIGHT)); sha=fingerprint(gen/WEIGHT)
            write(gen/'training.json',dict(status='candidate_unverified',base_snapshot=tree_snapshot(base),adapter_sha256=sha,parameter_evidence={'changed':True}))
            write(gen/'primary.json',dict(schema=1,adapter_sha256=sha,samples=25,reconstruction_screen_passed=True,semantic_review_required=True))
            va=job/'vision'; va.mkdir(); write(va/'adapter_config.json',{}); save_file({'lora':torch.ones(1)},str(va/'adapter_model.safetensors'))
            snap=adapter_snapshot(va); binding=dict(base_snapshot=base_snapshot(base),adapter_snapshot=snap,data_snapshot={'manifest_sha256':'fixture'})
            write(va/'training.json',dict(binding,kind='qwen3-vl-lora',status='candidate_unverified',base=str(base),weights_sha256=snap['adapter_model.safetensors'],parameter_evidence={'changed':True}))
            write(va/'primary.json',dict(binding,baseline_adapter_snapshot=None,control_screen_passed=True,semantic_review_required=True,approved_for_activation=False,minimum_per_task=20))
            versions=ModelVersions(data,base,base)
            reviewer, projection = root/'reviewer', root/'projection'
            reviewer.write_bytes(b'independent reviewer'); projection.write_bytes(b'projection')
            rows = [dict(id=str(i),group=str(i%2)) for i in range(20)]
            for kind,reg,folder,base_hash,weights in [('generation',versions.generation,gen,tree_snapshot(base),{WEIGHT:sha}),('vision',versions.vision,va,base_snapshot(base),snap)]:
                primary = folder/'primary.json'
                with self.assertRaises(ValueError): reg.approve('legacy',folder,primary,'reviewer','notes')
                evidence,_ = reviewer_binding(SimpleNamespace(model=reviewer,mmproj=projection),'source-b','source-a',dict(base=base_hash,current=weights,parent=None))
                reviews = [dict(r,kind=kind,baseline={'verdict':'contradicted'},candidate={'verdict':'supported'}) for r in rows]
                write(folder/'report.json',dict(schema=1,kind=kind,screen_passed=True,approved_for_activation=False,comparable_policy=True,reviewer=evidence,external_snapshot=dict(minimum=20,rows=rows),semantic=dict(semantic_screen_passed=True,rows=reviews),primary_report=str(primary),binding=dict(training=fingerprint(folder/'training.json'),weights=weights,primary=fingerprint(primary))))
                reg.approve('v1',folder,folder/'report.json','reviewer','notes')
            factory=lambda b,a:(b,a)
            self.assertIsNone(selection(models,data,worker_factory=factory)['vision_worker'])
            versions.generation.activate('v1'); versions.vision.activate('v1')
            chosen=selection(models,data,worker_factory=factory)
            self.assertEqual(chosen['vision_worker'],(base,va)); self.assertEqual(chosen['adapter'],gen)
            self.assertEqual(chosen['vision_mode'],'approved_peft'); self.assertEqual(chosen['data_dir'],data)
            self.assertEqual(chosen['model_versions'],{'generation':'v1','vision':'v1'})
            self.assertEqual(selection(models,data,vision_override=(base,va),worker_factory=factory)['data_dir'],data/'experimental-models')
            self.assertEqual(learning_record(job)['models']['generation']['weight'],sha)
            versions.vision.rollback(); self.assertEqual(selection(models,data,worker_factory=factory)['adapter'],gen)
            save_file({'unet.a':torch.zeros(1)},str(gen/WEIGHT))
            with self.assertRaises(ValueError): selection(models,data,worker_factory=factory)
            with self.assertRaises(ValueError): learning_record(job)
