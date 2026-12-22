"""Native learning lifecycle integration; model computation is simulated."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file
from approval_fixture import comprehensive
from test_auto_audit import identity
from zhengdao.checkpoint import fingerprint, tree_snapshot
from zhengdao.evaluation_jobs import Evaluations, run_attempt
from zhengdao.inference_binding import selection
from zhengdao.job_guard import lease
from zhengdao.label_audit import screen
from zhengdao.learning_center import LearningCenter
from zhengdao.learning_jobs import Jobs, main
from zhengdao.learning_run import prepare_and_run
from zhengdao.learning_versions import Versions
from zhengdao.native_actions import NativeActions
from zhengdao.photo_labels import FIELDS
from zhengdao.vision_validation import base_snapshot, adapter_snapshot


class ClosedLoopTest(unittest.TestCase):
    def test_two_rounds_native_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); models = root/'models'; base = models/'vision'
            base.mkdir(parents=True); (base/'config.json').write_text('{}')
            save_file({'base':torch.ones(1)}, str(base/'model.safetensors'))
            unet = models/'sdxl/unet'; unet.mkdir(parents=True)
            save_file({'base':torch.ones(1)}, str(unet/'model.fp16.safetensors'))
            center = LearningCenter(root); jobs = Jobs(root,models)
            evaluations = Evaluations(jobs); versions = Versions(root,models,jobs)
            api = NativeActions(center,jobs,evaluations,versions,lease=lease,release=lambda:None)
            photos = root/'photos'; photos.mkdir()
            def add(i):
                Image.frombytes('RGB',(200,200),random.Random(i).randbytes(120000)).save(photos/f'{i}.png')
            for i in range(5): add(i)
            api.dispatch('import',{'folder':str(photos)})
            answer = dict({k:'证据' for k in FIELDS},primary='风光',tags='')
            def audit(db,im,d):
                return screen(im,d,answer,identity(1),identity(2),lambda im,a:{k:dict(verdict='supported',reason='证据') for k in FIELDS})
            def runner(cmd,check):
                folder=Path(cmd[cmd.index('--output')+1]); folder.mkdir()
                parent=Path(cmd[cmd.index('--parent')+1]) if '--parent' in cmd else None
                meta=dict(status='candidate_unverified',parameter_evidence={'changed':True})
                if folder.name=='vision':
                    weight=folder/'adapter_model.safetensors'
                    (folder/'adapter_config.json').write_text('{}')
                    save_file({'lora':torch.ones(2)},str(weight))
                    meta.update(kind='qwen3-vl-lora',base=str(base),base_snapshot=base_snapshot(base),adapter_snapshot=adapter_snapshot(folder),data_snapshot={'manifest_sha256':'fixture'},parent_snapshot=adapter_snapshot(parent) if parent else None,weights_sha256=fingerprint(weight))
                else:
                    weight=folder/'pytorch_lora_weights.safetensors'
                    save_file({'unet.a':torch.ones(2)},str(weight))
                    meta.update(base_snapshot=tree_snapshot(models/'sdxl'),adapter_sha256=fingerprint(weight))
                (folder/'training.json').write_text(json.dumps(meta))
            def train(name, previous=None):
                req=dict(name=name,vision_base=str(base),previous=previous)
                with patch('zhengdao.learning_jobs.subprocess.Popen') as launch:
                    launch.return_value.poll.return_value=None
                    self.assertEqual(api.dispatch('train',req)['status'],'running')
                    launch.return_value.poll.return_value=0
                with patch('zhengdao.learning_audit_config.build',return_value=audit), patch('zhengdao.learning_run.prepare_and_run',side_effect=lambda **kw:prepare_and_run(**kw,runner=runner,variants=1)):
                    main(jobs.root/name)
                self.assertEqual(api.dispatch('job',{'name':name})['status'],'candidate_unverified')
            train('first')
            self.assertEqual(selection(models,root)['model_versions'],dict(generation=None,vision=None))
            for kind in ('vision','generation'):
                req=dict(name='first',kind=kind,version='first',reviewer='fixture',notes='synthetic evidence only')
                with self.assertRaises(ValueError): api.dispatch('activate',req)
                with patch('zhengdao.evaluation_jobs.subprocess.Popen') as launch:
                    launch.return_value.poll.return_value=None
                    ident=api.dispatch('evaluate',req)['id']
                    launch.return_value.poll.return_value=0
                def evaluate(config,dest):
                    dest.mkdir(); adapter=versions.candidate('first',kind)
                    meta=json.loads((adapter/'training.json').read_text()); primary=dest/'primary.json'
                    if kind=='vision':
                        binding={k:meta[k] for k in ('base_snapshot','adapter_snapshot','data_snapshot')}
                        primary.write_text(json.dumps(dict(binding,baseline_adapter_snapshot=None,control_screen_passed=True,semantic_review_required=True,approved_for_activation=False,minimum_per_task=20)))
                        weights=adapter_snapshot(adapter)
                    else:
                        weights={'pytorch_lora_weights.safetensors':meta['adapter_sha256']}
                        primary.write_text(json.dumps(dict(schema=1,adapter_sha256=meta['adapter_sha256'],samples=20,reconstruction_screen_passed=True,semantic_review_required=True)))
                    report=comprehensive(root,adapter,kind,primary,meta['base_snapshot'],weights)
                    target=dest/'comprehensive.json'; report.replace(target)
                    return dict(report=str(target),screen_passed=True,approved_for_activation=False)
                run_attempt(evaluations.folder(ident),evaluate)
                result=api.dispatch('evaluation_status',{'id':ident})['result']
                self.assertFalse(result['approved_for_activation'])
                api.dispatch('approve',dict(req,report=result['report']))
                self.assertIsNone(api.dispatch('versions',{})[kind]['active'])
                self.assertTrue(api.dispatch('activate',req)['restart_required'])
            selected=selection(models,root,worker_factory=lambda b,a:(b,a))
            self.assertEqual(selected['model_versions'],dict(generation='first',vision='first'))
            self.assertEqual(selected['vision_worker'][1],jobs.root/'first/output/vision')
            self.assertEqual(selected['adapter'],jobs.root/'first/output/generation')
            add(5); api.dispatch('import',{'folder':str(photos)})
            train('second','first')
            config=json.loads((jobs.root/'second/request.json').read_text())
            self.assertEqual(config['vision_parent'],str(jobs.root/'first/output/vision'))
            self.assertEqual(config['generation_parent'],str(jobs.root/'first/output/generation'))
            self.assertEqual(selection(models,root,worker_factory=lambda b,a:(b,a))['model_versions'],dict(generation='first',vision='first'))
            for kind in ('vision','generation'): api.dispatch('rollback',{'kind':kind})
            self.assertEqual(selection(models,root)['model_versions'],dict(generation=None,vision=None))
