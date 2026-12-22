import json, random, tempfile, unittest
from pathlib import Path
from PIL import Image
from zhengdao.intake import ingest
from zhengdao.photo_labels import FIELDS
from zhengdao.label_audit import screen
from zhengdao.learning_run import prepare_and_run
from zhengdao.vision_learning import load_dataset
from zhengdao.checkpoint import fingerprint
from test_auto_audit import identity


class PipelineTest(unittest.TestCase):
    def test_import_to_training_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); photos=root/'photos'; photos.mkdir(); db=root/'db'
            for i in range(5):
                Image.frombytes('RGB',(200,200),random.Random(i).randbytes(120000)).save(photos/f'{i}.png')
            ingest(photos,db)
            answer=dict({k:'证据' for k in FIELDS},primary='风光',tags='')
            def audit(db,im,d):
                return screen(im,d,answer,identity(1),identity(2),lambda im,a:{k:dict(verdict='supported',reason='证据') for k in FIELDS})
            models=root/'models'; base=root/'base'; corpus=root/'corpus'; out=root/'out'
            (models/'sdxl/unet').mkdir(parents=True); base.mkdir()
            for p in (models/'sdxl/unet/a.fp16.safetensors',base/'a.safetensors',base/'config.json'): p.touch()
            calls=[]
            def runner(cmd,check):
                calls.append(cmd[2]); folder=Path(cmd[cmd.index('--output')+1]); folder.mkdir()
                if folder.name=='vision':
                    rows=load_dataset(Path(cmd[cmd.index('--manifest')+1])); self.assertTrue(all(rows.values()))
                    name,key='adapter_model.safetensors','weights_sha256'
                else:
                    for split in ('train','holdout'):
                        pairs=list((Path(cmd[cmd.index('--corpus')+1])/split).glob('*/edit.json')); self.assertTrue(pairs)
                        for p in pairs:
                            for f in ('source.png','target.png','mask.png'): self.assertTrue((p.parent/f).is_file())
                    name,key='pytorch_lora_weights.safetensors','adapter_sha256'
                w=folder/name; w.write_bytes(b'simulated candidate')
                (folder/'training.json').write_text(json.dumps(dict(status='candidate_unverified',parameter_evidence={'changed':True},**{key:fingerprint(w)})))
            result=prepare_and_run(db,corpus,models,base,out,auditor=audit,variants=1,runner=runner)
            self.assertEqual(calls,['zhengdao.vision_learning','zhengdao.train'])
            self.assertEqual(result['status'],'candidate_unverified')
            manifest=corpus/'vision/dataset.jsonl'; rows=manifest.read_text().splitlines(); r=json.loads(rows[0]); r['automatic_review']['value']='篡改'; rows[0]=json.dumps(r); manifest.write_text('\n'.join(rows))
            with self.assertRaises(ValueError): load_dataset(manifest)
