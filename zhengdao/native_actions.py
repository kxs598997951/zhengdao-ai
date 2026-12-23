"""Transport-independent desktop learning actions."""
from contextlib import nullcontext


class NativeActions:
    def __init__(self, center, jobs, evaluations, versions, *, lease, release):
        self.center, self.jobs = center, jobs
        self.evaluations, self.versions = evaluations, versions
        self.lease, self.release = lease, release

    def dispatch(self, action, req):
        if action == 'storage':
            from .storage import describe
            return describe(self.jobs.root.parent.parent,self.jobs.models)
        if action == 'job':
            return self.jobs.status(req.get('name'))
        if action == 'evaluation_status':
            return self.evaluations.status(req.get('id'))
        if action == 'cancel_training':
            return self.jobs.cancel()
        if action == 'cancel_evaluation':
            return self.evaluations.cancel()
        if self.jobs.busy() or self.evaluations.busy():
            raise ValueError('模型任务运行中，请等待完成')
        launch = action in ('train', 'resume', 'evaluate', 'retry_evaluation')
        with (nullcontext() if launch else self.lease(self.jobs.lock)):
            if launch:
                self.release()
            if action == 'train':
                if not self.center.database.is_file():
                    raise ValueError('请先导入素材')
                return self.jobs.start(self.center.database, req)
            if action == 'resume':
                return self.jobs.resume(req['name'])
            if action == 'evaluate':
                return self.evaluations.start(req)
            if action == 'retry_evaluation':
                return self.evaluations.start(req, retry=req['id'])
            if action in ('versions', 'report', 'approve', 'activate', 'rollback'):
                return self.versions.dispatch(action, req)
            if action == 'hardware':
                from .hardware import probe_isolated
                return probe_isolated().status()
            return self.center.dispatch(action, req)
