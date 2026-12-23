"""SDXL / SD1.5 worker: exit before the next vision or generation phase starts."""
import json
import sys
from pathlib import Path


def main(root):
    import numpy as np
    from .xl import XL
    from .xl_retry import resource_failure, StageError
    root = Path(root)
    try:
        req = json.loads((root/'request.json').read_text(encoding='utf-8'))
        rgb = np.load(root/'rgb.npy', allow_pickle=False, mmap_mode='r')
        mask = np.load(root/'mask.npy', allow_pickle=False, mmap_mode='r')
        if req.get("mode") == "sd15":
            from .hardware import probe
            from .adaptive_edit import sd15_policy, sd15_resolution
            from .local_engines import LocalDiffusion
            if req.get("adapter"):
                raise ValueError("SD1.5 不能使用 SDXL 适配器。")
            resources=probe()
            try:
                device = sd15_policy(resources)
            except ValueError as exc:
                raise StageError(str(exc), resource=True) from exc
            requested=req.get("max_side",512)
            if type(requested) is not int or requested not in (512,768):
                raise ValueError("无效的 SD1.5 推理尺寸档位")
            side=min(requested,sd15_resolution(resources))
            engine = LocalDiffusion(req["path"], {
                "device": device, "sequential": True, "steps": 30,
                "negative": req["negative"], "seed": req["seed"], "max_side": side})
            try:
                result = engine.generate(rgb, mask, req["prompt"])
            finally:
                engine.release()
            policies = ["sd15:" + device, f"max_side:{side}"]
        else:
            engine = XL(req["path"], req.get("adapter"))
            result = engine._generate_local(rgb, mask, req["prompt"], req["negative"], req["seed"], req.get("mode","full"), root/"offload")
            policies = engine.policies
        np.save(root/'result.npy', result, allow_pickle=False)
        report = {'ok': True, 'policies': policies}
    except Exception as exc:
        report = {'ok': False, 'error': str(exc), 'resource': resource_failure(exc)}
    (root/'report.json').write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
