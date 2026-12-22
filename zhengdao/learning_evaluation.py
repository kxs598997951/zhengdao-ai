"""Run the existing primary and external evaluations from the learning center."""
import json
import subprocess
import sys
from pathlib import Path


def evaluate_job(jobs, req, destination=None):
    from .learning_versions import Versions
    from .generalization import inventory
    from .external_inference import run
    from .local_engines import ManagedVision
    name, kind = req['name'], req['kind']
    adapter = Versions(jobs.root.parent.parent,jobs.models,jobs).candidate(name,kind)
    folder = jobs.root/name
    config = json.loads((folder/'request.json').read_text(encoding='utf-8'))
    corpus = Path(config['corpus'])
    root = Path(req['external_root']).resolve(strict=True)
    cases = json.loads(Path(req['cases']).read_text(encoding='utf-8'))
    snapshot = inventory(corpus,root,cases)
    worker = ManagedVision(req['reviewer_binary'],req['reviewer_model'],req['reviewer_projection'])
    base = Path(config['vision_base']) if kind=='vision' else jobs.models/'sdxl'
    parent = config.get(kind+'_parent')
    dest = Path(destination) if destination is not None else folder/'evaluation'/kind
    dest.mkdir(parents=True,exist_ok=False)
    primary = dest/'primary.json'
    if kind=='vision':
        cmd = [sys.executable,'-m','zhengdao.vision_validation','--base',str(base),'--manifest',str(corpus/'vision'/'dataset.jsonl'),'--adapter',str(adapter),'--report',str(primary)]
        if parent: cmd.extend(['--baseline',parent])
        result = subprocess.run(cmd)
        if result.returncode not in (0,1) or not primary.is_file():
            raise ValueError('视觉主评估未生成报告')
    else:
        from .generation_comparison import compare
        compare(base,corpus/'generation',adapter,dest/'primary',parent=parent)
        primary = dest/'primary'/'report.json'
    report = dest/'comprehensive.json'
    result = run(snapshot,corpus,root,kind,base,adapter,parent,primary,worker,req['reviewer_source'],req['evaluated_source'],report)
    return dict(report=str(report),screen_passed=result['screen_passed'],approved_for_activation=False)
