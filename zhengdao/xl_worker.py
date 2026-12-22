"""SDXL worker: exit before the next vision or generation phase starts."""
import json
import sys
from pathlib import Path


def main(root):
    import numpy as np
    from .xl import XL
    from .xl_retry import resource_failure
    root = Path(root)
    try:
        req = json.loads((root/'request.json').read_text(encoding='utf-8'))
        engine = XL(req['path'], req.get('adapter'))
        rgb = np.load(root/'rgb.npy', allow_pickle=False, mmap_mode='r')
        mask = np.load(root/'mask.npy', allow_pickle=False, mmap_mode='r')
        result = engine._generate_local(rgb, mask, req['prompt'], req['negative'], req['seed'], req.get('mode','full'), root/'offload')
        np.save(root/'result.npy', result, allow_pickle=False)
        report = {'ok': True, 'policies': engine.policies}
    except Exception as exc:
        report = {'ok': False, 'error': str(exc), 'resource': resource_failure(exc)}
    (root/'report.json').write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
