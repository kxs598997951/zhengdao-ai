"""Single local training job; report process evidence, never invented progress."""
import json
import os
import subprocess
import sys
from pathlib import Path


class Jobs:
    def __init__(self, root, models):
        self.root = Path(root).resolve()/'learning'/'jobs'
        self.models = Path(models).resolve()
        self.process = None
        self.job = None

    def busy(self):
        return self.process is not None and self.process.poll() is None

    def start(self, database, req):
        if self.busy():
            raise ValueError('已有训练任务运行中')
        name = req['name']
        if not isinstance(name,str) or not name.isascii() or not name.replace('-','').replace('_','').isalnum() or len(name)>64:
            raise ValueError('任务名称仅允许英文、数字、横线和下划线')
        base = Path(req['vision_base']).expanduser()
        if not base.is_absolute() or not (base/'config.json').is_file() or not list(base.glob('*.safetensors')):
            raise ValueError('请选择可训练的视觉原始权重目录')
        epochs = req.get('epochs',1)
        if type(epochs) is not int or not 1<=epochs<=100:
            raise ValueError('训练轮次无效')
        folder = self.root/name
        folder.mkdir(parents=True,exist_ok=False)
        options = dict(epochs=epochs)
        previous = req.get('previous')
        if previous:
            if previous not in self.names() or previous == name:
                raise ValueError('未知历史任务')
            old = self.root/previous
            if not (old/'result.json').is_file():
                raise ValueError('历史训练尚未成功')
            options.update(previous=str(old/'corpus'),vision_parent=str(old/'output'/'vision'),generation_parent=str(old/'output'/'generation'))
        config = dict(database=str(Path(database).resolve()),corpus=str(folder/'corpus'),models=str(self.models),vision_base=str(base.resolve()),output=str(folder/'output'),**options)
        (folder/'request.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
        with (folder/'train.log').open('wb') as log:
            self.process = subprocess.Popen([sys.executable,'-u','-m','zhengdao.learning_jobs',str(folder)],stdout=log,stderr=subprocess.STDOUT)
        self.job = name
        return self.status(name)

    def names(self):
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and (p/'request.json').is_file()) if self.root.exists() else []

    def status(self,name=None):
        name = name or self.job
        if name is None:
            return dict(status='idle',jobs=self.names())
        if name not in self.names():
            raise ValueError('未知任务')
        folder = self.root/name
        code = self.process.poll() if name==self.job and self.process else None
        state = 'running' if name==self.job and self.busy() else 'unknown'
        if (folder/'result.json').is_file():
            state = 'candidate_unverified'
        elif code is not None:
            state = 'failed'
        log = folder/'train.log'
        tail = ''
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-16000)); tail=stream.read().decode('utf-8',errors='replace')
        return dict(name=name,status=state,exit_code=code,log=tail,jobs=self.names())


def main(folder):
    from .learning_run import prepare_and_run
    folder = Path(folder)
    config = json.loads((folder/'request.json').read_text(encoding='utf-8'))
    result = prepare_and_run(**config)
    temp = folder/'result.tmp'
    temp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
    os.replace(temp,folder/'result.json')


if __name__ == '__main__':
    main(sys.argv[1])
