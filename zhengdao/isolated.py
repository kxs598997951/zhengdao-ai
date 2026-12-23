"""Run heavy model stages in a disposable local process, with disk-backed results."""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from .process_tree import spawn_options, stop_tree
from .cancellation import check, watch
from .storage import stage_root


def run_stage(module, request, arrays=None, *, timeout=None):
    check()
    import numpy as np
    from .xl_retry import StageError
    if timeout is None:
        timeout = float(os.environ.get('ZHENGDAO_STAGE_TIMEOUT', '3600'))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('模型任务超时设置必须为正数')
    with tempfile.TemporaryDirectory(prefix='zhengdao-stage-', dir=stage_root()) as temp:
        root = Path(temp)
        (root/'request.json').write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
        for name, array in (arrays or {}).items():
            if name not in ('rgb', 'mask'):
                raise ValueError('Invalid stage input')
            np.save(root/(name+'.npy'), array, allow_pickle=False)
        child = subprocess.Popen([sys.executable, '-m', module, str(root)], **spawn_options())
        try:
            with watch(child):
                code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise StageError(f'模型子进程超过 {timeout:g} 秒，已停止；请检查日志或调整超时设置。', resource=False) from exc
        finally:
            if child.poll() is None:
                stop_tree(child)
        report_path = root/'report.json'
        if not report_path.is_file():
            raise ValueError(f'模型子进程异常退出（{code}），请检查命令行日志。')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if code or not report.get('ok'):
            raise StageError(report.get('error') or f'模型子进程失败（{code}）',
                             resource=report.get('resource') is True, code=report.get('code'))
        result = root/'result.npy'
        return report, np.load(result, allow_pickle=False) if result.is_file() else None
