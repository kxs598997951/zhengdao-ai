import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from PIL import Image
from zhengdao.intake import ingest
from zhengdao.photo_labels import FIELDS
from zhengdao.learning_corpus import prepare, files
from zhengdao.learning_run import run
from zhengdao.learning_jobs import Jobs
from zhengdao.inference_binding import learning_record
from zhengdao.learning_versions import Versions
from zhengdao.checkpoint import fingerprint
from zhengdao.native_actions import NativeActions
from zhengdao.job_guard import lease


class ModePipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.photos = self.root/'photos'
        self.photos.mkdir()
        self.db = self.root/'db'
        self.jobs = Jobs(self.root,self.root/'models')
        self.base = self.root/'base'
        self.calls = []
        self.failed_kinds = set()
        for path in (self.base/'config.json',self.base/'model.safetensors',self.jobs.models/'sdxl/unet/model.fp16.safetensors'):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b'fixture')
        self.add_photos(0,5)

    def add_photos(self,start,end):
        for i in range(start,end):
            Image.frombytes('RGB',(200,200),random.Random(i).randbytes(120000)).save(self.photos/f'{i}.png')
        ingest(self.photos,self.db)

    def review(self):
        from zhengdao.label_review import connection
        with connection(self.db) as db, db:
            answer = json.dumps(dict({k:'证据' for k in FIELDS},primary='测试',tags=''),ensure_ascii=False)
            for row in db.execute('select digest from photos'):
                db.execute('insert or ignore into label_reviews values (?,?,?,?,?,?)',(row['digest'],'fixture',1,answer,answer,'["primary"]'))

    def runner(self,cmd,check):
        folder=Path(cmd[cmd.index('--output')+1]); kind=folder.name
        self.calls.append(kind)
        if kind in self.failed_kinds:
            raise subprocess.CalledProcessError(1,cmd)
        folder.mkdir()
        key, name = ('weights_sha256','adapter_model.safetensors') if kind=='vision' else ('adapter_sha256','pytorch_lora_weights.safetensors')
        w=folder/name; w.write_bytes(b'fixture candidate')
        (folder/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True},**{key:fingerprint(w)})))

    def test_generation_corpus_without_labels_and_incremental(self):
        a,b=self.root/'a',self.root/'b'
        prepare(self.db,a,mode='generation',variants=1)
        self.assertEqual((a/'vision/dataset.jsonl').read_text(),'')
        old=json.loads((a/'manifest.json').read_text())
        self.assertTrue(all(list((a/'generation'/s).glob('*/edit.json')) for s in ('train','holdout')))
        self.add_photos(5,6)
        prepare(self.db,b,previous=a,mode='generation',variants=1)
        new=json.loads((b/'manifest.json').read_text())
        self.assertEqual(len(new['photos']),6)
        self.assertTrue(all(new['files'][p]==h for p,h in old['files'].items()))
        self.assertEqual(files(a),old['files'])
        with self.assertRaises(ValueError): prepare(self.db,self.root/'c',previous=b,mode='vision',variants=1)

    def test_vision_corpus_no_generation_and_joint_compatibility(self):
        self.review()
        a,b,c=self.root/'a',self.root/'b',self.root/'c'
        prepare(self.db,a,mode='vision',variants=1)
        self.assertFalse((a/'generation').exists())
        self.assertEqual({json.loads(x)['split'] for x in (a/'vision/dataset.jsonl').read_text().splitlines()},{'train','holdout'})
        prepare(self.db,b,variants=1)
        old=json.loads((b/'manifest.json').read_text())
        prepare(self.db,c,previous=b,mode='vision',variants=1)
        self.assertEqual(files(b),old['files'])
        self.assertEqual(json.loads((c/'manifest.json').read_text())['photos'],old['photos'])

    def test_native_generation_start_status_candidate_and_resume_guard(self):
        evaluations=SimpleNamespace(busy=lambda:False)
        versions=Versions(self.root,self.jobs.models,self.jobs)
        api=NativeActions(SimpleNamespace(database=self.db),self.jobs,evaluations,versions,lease=lease,release=lambda:None)
        with patch('zhengdao.learning_jobs.subprocess.Popen') as launch:
            launch.return_value.poll.return_value=None
            result=api.dispatch('train',{'name':'gen','mode':'generation','auto_audit':True})
            self.assertEqual(result['status'],'running')
            launch.return_value.poll.return_value=0
        folder=self.jobs.root/'gen'; conf=json.loads((folder/'request.json').read_text())
        self.assertIsNone(conf['vision_base']); self.assertIsNone(conf['audit_config'])
        prepare(self.db,Path(conf['corpus']),mode='generation',variants=1)
        result=run(conf['corpus'],conf['models'],None,conf['output'],mode='generation',runner=self.runner)
        (folder/'result.json').write_text(json.dumps(result))
        self.assertEqual(self.jobs.status()['status'],'candidate_unverified')
        self.assertEqual(versions.candidate('gen','generation'),folder/'output/generation')
        with self.assertRaises(ValueError): versions.candidate('gen','vision')
        with self.assertRaises(ValueError): self.jobs.resume('gen')
        with patch('zhengdao.learning_jobs.subprocess.Popen') as launch:
            launch.return_value.poll.return_value=None
            self.jobs.start(self.db,{'name':'gen2','mode':'generation','previous':'gen'})
        next_req=json.loads((self.jobs.root/'gen2/request.json').read_text())
        self.assertEqual(next_req['generation_parent'],str(folder/'output/generation'))
        self.assertNotIn('vision_parent',next_req)

    def test_partial_candidate_and_poll_cancelled(self):
        self.review()
        folder=self.jobs.root/'round'; folder.mkdir(parents=True)
        c=folder/'corpus'; o=folder/'output'
        (folder/'request.json').write_text(json.dumps({'mode':'joint'}))
        prepare(self.db,c,variants=1)
        self.failed_kinds={'vision'}
        result=run(c,self.jobs.models,self.base,o,mode='joint',runner=self.runner)
        (folder/'result.json').write_text(json.dumps(result))
        status=self.jobs.status('round')
        self.assertEqual(status['status'],'partial')
        self.assertEqual(status['stages']['vision']['status'],'failed')
        self.assertEqual(status['stages']['generation']['status'],'candidate_unverified')
        self.assertEqual(self.jobs.status('round',verify=False)['status'],'partial')
        versions=Versions(self.root,self.jobs.models,self.jobs)
        self.assertEqual(versions.candidate('round','generation'),o/'generation')
        with self.assertRaises(ValueError): versions.candidate('round','vision')
        (folder/'cancelled.json').write_text('{}')
        self.assertEqual(self.jobs.status('round')['status'],'cancelled')
        self.assertEqual(self.jobs.status('round',verify=False)['status'],'cancelled')
        self.assertEqual(versions.candidate('round','generation'),o/'generation')
        with patch('zhengdao.learning_jobs.subprocess.Popen') as launch:
            launch.return_value.poll.return_value=None
            self.assertEqual(self.jobs.resume('round')['status'],'running')
            launch.return_value.poll.return_value=0
        self.failed_kinds.clear()
        result=run(c,self.jobs.models,self.base,o,mode='joint',resume=True,runner=self.runner)
        (folder/'result.json').write_text(json.dumps(result))
        self.assertEqual(self.jobs.status('round')['status'],'candidate_unverified')
        self.assertEqual(self.calls,['vision','generation','vision'])

    def test_independent_evaluation_routes(self):
        import sys
        from unittest.mock import Mock
        from zhengdao.learning_evaluation import evaluate_job
        self.review()
        external=self.root/'external'; external.mkdir()
        cases=[]
        for i in range(20):
            path=external/f'{i}.png'
            Image.frombytes('RGB',(200,200),random.Random(100+i).randbytes(120000)).save(path)
            cases.append(dict(id=str(i),group=str(i%2),scene='fixture',subject='fixture',intent='describe',question='fixture',reviewer='fixture',path=path.name))
        cases_path=self.root/'cases.json'; cases_path.write_text(json.dumps(cases))
        for kind in ('vision','generation'):
            folder=self.jobs.root/kind; folder.mkdir(parents=True)
            c,o=folder/'corpus',folder/'output'
            prepare(self.db,c,mode=kind,variants=1)
            base=str(self.base) if kind=='vision' else None
            (folder/'request.json').write_text(json.dumps(dict(mode=kind,corpus=str(c),vision_base=base)))
            result=run(c,self.jobs.models,base,o,mode=kind,runner=self.runner)
            (folder/'result.json').write_text(json.dumps(result))
            run_eval=Mock(return_value={'screen_passed':False}); compare=Mock(); worker=Mock()
            modules={'zhengdao.external_inference':SimpleNamespace(run=run_eval),
                     'zhengdao.generation_comparison':SimpleNamespace(compare=compare),
                     'zhengdao.local_engines':SimpleNamespace(ManagedVision=worker)}
            def primary(cmd):
                Path(cmd[cmd.index('--report')+1]).write_text('{}')
                return SimpleNamespace(returncode=1)
            req=dict(name=kind,kind=kind,external_root=str(external),cases=str(cases_path),reviewer_binary='bin',reviewer_model='model',reviewer_projection='proj',reviewer_source='b',evaluated_source='a')
            with patch.dict(sys.modules,modules), patch('zhengdao.learning_evaluation.subprocess.run',side_effect=primary) as vision:
                report=evaluate_job(self.jobs,req)
                self.assertFalse(report['approved_for_activation'])
                self.assertFalse(report['screen_passed'])
                self.assertEqual(len(run_eval.call_args.args[0]['rows']),20)
                self.assertEqual(run_eval.call_args.args[5],o/kind)
                self.assertEqual(vision.call_count,int(kind=='vision'))
                self.assertEqual(compare.call_count,int(kind=='generation'))
                other='generation' if kind=='vision' else 'vision'
                with self.assertRaises(ValueError): evaluate_job(self.jobs,dict(req,kind=other))

    def test_candidates_are_not_activated_by_training(self):
        self.review()
        from zhengdao.inference_binding import selection
        versions=Versions(self.root,self.jobs.models,self.jobs)
        for kind in ('vision','generation'):
            folder=self.jobs.root/kind; folder.mkdir(parents=True)
            c,o=folder/'corpus',folder/'output'
            prepare(self.db,c,mode=kind,variants=1)
            (folder/'request.json').write_text('{}')
            result=run(c,self.jobs.models,self.base,o,mode=kind,runner=self.runner)
            (folder/'result.json').write_text(json.dumps(result))
            self.assertEqual(versions.candidate(kind,kind),o/kind)
            with self.assertRaises(ValueError): versions.dispatch('activate',dict(kind=kind,version='unapproved'))
        chosen=selection(self.jobs.models,self.root)
        self.assertEqual(chosen['model_versions'],{'vision':None,'generation':None})
