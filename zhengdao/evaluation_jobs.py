"""Persistent evaluation attempts. Retry starts a new attempt, preserving evidence."""
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from .job_guard import lease, occupied
from .process_tree import spawn_options, stop_tree


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Evaluations:
    def __init__(self, jobs):
        self.jobs = jobs
        self.root = jobs.root.parent/'evaluations'
        self.process = None
        self.current = None

    def busy(self):
        return self.process is not None and self.process.poll() is None

    def folder(self, ident):
        if not isinstance(ident, str) or len(ident)!=32 or any(c not in '0123456789abcdef' for c in ident):
            raise ValueError('无效评估编号')
        folder = self.root/ident
        if not (folder/'request.json').is_file():
            raise ValueError('评估任务不存在')
        return folder

    def start(self, req, retry=None):
        if self.busy() or self.jobs.busy():
            raise ValueError('模型资源正在使用')
        if retry:
            if self.status(retry)['status'] not in ('failed','interrupted'):
                raise ValueError('仅可重试失败或中断的评估')
            req = read(self.folder(retry)/'request.json')['request']
        if req['name'] not in self.jobs.names() or req['kind'] not in ('vision','generation'):
            raise ValueError('未知训练任务或模型类型')
        ident = uuid.uuid4().hex
        folder = self.root/ident
        folder.mkdir(parents=True)
        save(folder/'request.json', dict(request=req, models=str(self.jobs.models), jobs=str(self.jobs.root), retry_of=retry))
        save(folder/'state.json', dict(status='queued'))
        self.current = ident
        save(self.root/'latest.json', dict(id=ident))
        try:
            with (folder/'evaluation.log').open('wb') as log:
                self.process = subprocess.Popen([sys.executable,'-u','-m','zhengdao.evaluation_jobs',str(folder)], stdout=log, stderr=subprocess.STDOUT, **spawn_options())
        except OSError as exc:
            save(folder/'state.json',dict(status='failed',error=str(exc)))
            raise
        return self.status(ident)

    def cancel(self):
        if not self.busy():
            raise ValueError('没有本客户端可取消的评估任务')
        stop_tree(self.process)
        folder = self.folder(self.current)
        if read(folder/'state.json')['status'] in ('queued', 'running'):
            save(folder/'state.json', dict(status='interrupted', error='用户取消'))
        return self.status(self.current)

    def status(self, ident=None):
        if ident is None:
            if not (self.root/'latest.json').is_file():
                return dict(status='idle', log='')
            ident = read(self.root/'latest.json')['id']
        folder = self.folder(ident)
        state = read(folder/'state.json')
        if state['status'] in ('queued','running') and not (ident==self.current and self.busy()) and not occupied(folder/'attempt.lock'):
            state = dict(status='interrupted')
        log = folder/'evaluation.log'
        tail = ''
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-16000)); tail=stream.read().decode('utf-8',errors='replace')
        return dict(id=ident,log=tail,**state)


def run_attempt(folder, evaluate):
    folder = Path(folder)
    config = read(folder/'request.json')
    with lease(folder/'attempt.lock'):
        try:
            with lease(Path(config['models'])/'.learning-resource.lock'):
                save(folder/'state.json',dict(status='running'))
                print('开始评估：'+config['request']['kind'],flush=True)
                result = evaluate(config,folder/'evidence')
                save(folder/'state.json',dict(status='completed',result=result))
                print('评估结束；不自动激活模型',flush=True)
        except Exception as exc:
            save(folder/'state.json',dict(status='failed',error=str(exc)))
            raise


def main(folder):
    from .storage import configure_cache
    configure_cache()
    def evaluate(config, dest):
        from .learning_jobs import Jobs
        from .learning_evaluation import evaluate_job
        jobs = Jobs(Path(config['jobs']).parent.parent,config['models'])
        return evaluate_job(jobs,config['request'],destination=dest)
    run_attempt(folder,evaluate)


if __name__ == '__main__':
    main(sys.argv[1])
