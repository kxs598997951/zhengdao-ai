"""Run heavy model stages in a disposable local process, with disk-backed results."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run_stage(module, request, arrays=None):
    import numpy as np
    from .xl_retry import StageError
    with tempfile.TemporaryDirectory(prefix='zhengdao-stage-') as temp:
        root = Path(temp)
        (root/'request.json').write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
        for name, array in (arrays or {}).items():
            if name not in ('rgb', 'mask'):
                raise ValueError('Invalid stage input')
            np.save(root/(name+'.npy'), array, allow_pickle=False)
        child = subprocess.Popen([sys.executable, '-m', module, str(root)])
        try:
            code = child.wait()
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        report_path = root/'report.json'
        if not report_path.is_file():
            raise ValueError(f'模型子进程异常退出（{code}），请检查命令行日志。')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if code or not report.get('ok'):
            raise StageError(report.get('error') or f'模型子进程失败（{code}）',
                             resource=report.get('resource') is True)
        result = root/'result.npy'
        return report, np.load(result, allow_pickle=False) if result.is_file() else None
