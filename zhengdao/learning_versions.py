"""Learning center version actions; reuse the strict registry, never bypass approval."""
import json
from pathlib import Path


class Versions:
    def __init__(self, root, models, jobs):
        self.root, self.models, self.jobs = Path(root), Path(models), jobs

    def candidate(self, name, kind):
        if kind not in ('vision','generation') or name not in self.jobs.names():
            raise ValueError('未知任务或模型类型')
        state = self.jobs.status(name)['status']
        if state not in ('candidate_unverified','partial','cancelled'):
            raise ValueError('训练权重尚未完整发布')
        output = self.jobs.root/name/'output'
        from .inference_binding import learning_record
        record = learning_record(output)
        if state == 'cancelled' and not ('commands' in record['identity'] or 'mode' in record['identity'] or record['identity'].get('isolate_failures') is True):
            raise ValueError('旧版取消任务须先恢复并完成发布校验')
        if record['models'].get(kind,{}).get('status') != 'candidate_unverified':
            raise ValueError('所选模型没有已发布候选权重')
        return output/kind

    def registry(self, kind, adapter=None, version=None, rollback=False):
        from .model_registry import Registry, read_json
        if kind == 'generation':
            return Registry(self.root/'generation_registry.json',self.models/'sdxl')
        if kind != 'vision':
            raise ValueError('未知模型类型')
        from .vision_registry import VisionRegistry
        reg = VisionRegistry(self.root/'vision_registry.json',self.models)
        state = reg.read()
        if adapter is None:
            target = state['history'][-1] if rollback and state['history'] else version
            if target is not None:
                if target not in state["versions"]:
                    raise ValueError("模型版本尚未审批")
                adapter = Path(state['versions'][target]['adapter'])
        if adapter is not None:
            reg.base = Path(read_json(adapter/'training.json')['base'])
        return reg

    def dispatch(self, action, req):
        if action == 'versions':
            return {k:self.registry(k).read() for k in ('vision','generation')}
        kind = req['kind']
        if action in ('report','approve'):
            adapter = self.candidate(req['name'],kind)
            report = Path(req['report']).expanduser()
            if not report.is_absolute() or not report.is_file():
                raise ValueError('请选择已有综合评估报告的绝对路径')
            if action == 'report':
                data = json.loads(report.read_text(encoding='utf-8'))
                if data.get('kind') != kind:
                    raise ValueError('评估报告类型不匹配')
                from .report_view import summary
                return dict(report=data,summary=summary(data))
            self.registry(kind,adapter).approve(req['version'],adapter,report,req['reviewer'],req['notes'])
        elif action == 'activate':
            self.registry(kind,version=req['version']).activate(req['version'])
        elif action == 'rollback':
            self.registry(kind,rollback=True).rollback()
        else:
            raise ValueError('未知版本操作')
        return dict(saved=True,restart_required=action in ('activate','rollback'))
