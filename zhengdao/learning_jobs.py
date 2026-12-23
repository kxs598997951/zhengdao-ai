"""Single local training job; report process evidence, never invented progress."""
import json
import os
import subprocess
import sys
from pathlib import Path
from .job_guard import lease, occupied
from .process_tree import spawn_options, stop_tree


class Jobs:
    def __init__(self, root, models):
        self.root = Path(root).resolve()/'learning'/'jobs'
        self.models = Path(models).resolve()
        self.process = None
        self.job = None
        self.lock = self.models/'.learning-resource.lock'

    def busy(self):
        return (self.process is not None and self.process.poll() is None) or occupied(self.lock)

    def start(self, database, req):
        if self.busy():
            raise ValueError('已有训练任务运行中')
        name = req['name']
        if not isinstance(name,str) or not name.isascii() or not name.replace('-','').replace('_','').isalnum() or len(name)>64:
            raise ValueError('任务名称仅允许英文、数字、横线和下划线')
        from .learning_run import selected_models
        mode = req.get('mode','joint')
        selected = selected_models(mode)
        base = Path(req.get('vision_base') or '.').expanduser()
        if 'vision' in selected and (not base.is_absolute() or not (base/'config.json').is_file() or not list(base.glob('*.safetensors'))):
            raise ValueError('请选择可训练的视觉原始权重目录')
        epochs = req.get('epochs',1)
        if type(epochs) is not int or not 1<=epochs<=100:
            raise ValueError('训练轮次无效')
        from .learning_audit_config import configure
        audit = configure(req) if 'vision' in selected else None
        folder = self.root/name
        options = dict(epochs=epochs,mode=mode)
        previous = req.get('previous')
        if previous:
            if previous not in self.names() or previous == name:
                raise ValueError('未知历史任务')
            old = self.root/previous
            from .learning_versions import Versions
            versions = Versions(self.root.parent.parent,self.models,self)
            for kind in selected:
                versions.candidate(previous,kind)
            options.update(previous=str(old/'corpus'),**{k+'_parent':str(old/'output'/k) for k in selected})
        config = dict(database=str(Path(database).resolve()),corpus=str(folder/'corpus'),models=str(self.models),vision_base=str(base.resolve()) if 'vision' in selected else None,output=str(folder/'output'),**options)
        config['audit_config'] = audit
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'request.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
        with (folder/'train.log').open('wb') as log:
            self.process = subprocess.Popen([sys.executable,'-u','-m','zhengdao.learning_jobs',str(folder)],stdout=log,stderr=subprocess.STDOUT, **spawn_options())
        self.job = name
        return self.status(name)

    def resume(self, name):
        if self.busy() or name not in self.names():
            raise ValueError('任务运行中或历史任务不存在')
        folder = self.root/name
        if (folder/'result.json').exists():
            old = json.loads((folder/'result.json').read_text(encoding='utf-8'))
            if old.get('status') not in ('partial','failed'):
                raise ValueError('已发布任务不能覆盖')
        (folder/'cancelled.json').unlink(missing_ok=True)
        with (folder/'train.log').open('ab') as log:
            self.process = subprocess.Popen([sys.executable,'-u','-m','zhengdao.learning_jobs',str(folder)],stdout=log,stderr=subprocess.STDOUT, **spawn_options())
        self.job = name
        return self.status(name)

    def cancel(self):
        if self.process is None or self.process.poll() is not None:
            raise ValueError('没有本客户端可取消的训练任务')
        stop_tree(self.process)
        (self.root/self.job/'cancelled.json').write_text('{}', encoding='utf-8')
        return self.status(self.job)

    def names(self):
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p/'request.json').is_file()) if self.root.exists() else []

    def status(self,name=None,*,verify=True):
        if name is None and self.job is None and (self.root/'active.json').is_file():
            name = json.loads((self.root/'active.json').read_text(encoding='utf-8'))['name']
        name = name or self.job
        if name is None:
            return dict(status='idle',jobs=self.names())
        if name not in self.names():
            raise ValueError('未知任务')
        folder = self.root/name
        code = self.process.poll() if name==self.job and self.process else None
        running = (name==self.job and self.process is not None and code is None) or (
            (folder/'attempt.lock').is_file() and occupied(folder/'attempt.lock'))
        result_path = folder/'result.json'
        receipt_path = folder/'output'/'published.json'
        if running:
            state = 'running'
        elif (folder/'cancelled.json').is_file():
            state = 'cancelled'
        elif result_path.is_file() or receipt_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
                if not verify:
                    state = result['status'] if result.get('status') in ('partial','failed') else 'published_unchecked'
                else:
                    from .inference_binding import learning_record
                    record = learning_record(folder/'output')
                    values = [m['status'] for m in record['models'].values()]
                    if all(x=='candidate_unverified' for x in values):
                        state = 'candidate_unverified'
                    elif 'candidate_unverified' in values and (result.get('status')=='partial' or receipt_path.is_file()):
                        state = 'partial'
                    elif result.get('status')=='failed':
                        state = 'failed'
                    else:
                        state = 'invalid'
            except (OSError,ValueError,KeyError,TypeError):
                state = 'invalid'
        elif code is not None:
            state = 'failed'
        else:
            state = 'unknown'
        log = folder/'train.log'
        tail = ''
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-16000)); tail=stream.read().decode('utf-8',errors='replace')
        # This lightweight stage journal is for UI display, not approval.
        stages = {}
        stage_path = folder/'output'/'stage_status.json'
        if stage_path.is_file():
            try:
                from .checkpoint import fingerprint
                journal = json.loads(stage_path.read_text(encoding='utf-8'))
                if journal['job'] == fingerprint(folder/'output'/'job.json'):
                    stages = journal['models']
                    if not running:
                        stages = {k:dict(v,status='interrupted') if v['status']=='running' else v for k,v in stages.items()}
            except (OSError,ValueError,KeyError,TypeError,AttributeError):
                stages = {}
        return dict(name=name,status=state,exit_code=code,log=tail,jobs=self.names(),stages=stages)


def main(folder):
    from .storage import configure_cache
    configure_cache()
    from .learning_run import prepare_and_run
    folder = Path(folder)
    config = json.loads((folder/'request.json').read_text(encoding='utf-8'))
    from .learning_run import run
    from .model_registry import atomic_json
    with lease(folder/'attempt.lock'), lease(Path(config['models'])/'.learning-resource.lock'):
        atomic_json(folder.parent/'active.json',dict(name=folder.name))
        audit_config = config.pop('audit_config',None)
        if Path(config['corpus']).exists():
            from .learning_run import selected_models
            if 'vision' in selected_models(config.get('mode','joint')):
                from .vision_learning import load_dataset
                load_dataset(Path(config['corpus'])/'vision'/'dataset.jsonl')
            options = {k:config[k] for k in ('epochs','vision_parent','generation_parent','mode') if k in config}
            result = run(config['corpus'],config['models'],config['vision_base'],config['output'],
                         resume=(Path(config['output'])/'job.json').is_file(),**options)
        else:
            from .learning_audit_config import build
            auditor = build(audit_config)
            result = prepare_and_run(**config,auditor=auditor)
        atomic_json(folder/'result.json',result)


if __name__ == '__main__':
    main(sys.argv[1])
