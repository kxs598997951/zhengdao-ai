"""Atomic local training checkpoints: tensors + JSON, never pickle."""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tree_snapshot(root):
    root = Path(root)
    files = {p.relative_to(root).as_posix(): fingerprint(p) for p in sorted(root.rglob('*'))
             if p.is_file() and p.suffix in ('.json', '.txt', '.model', '.jinja', '.safetensors')}
    if not any(p.endswith('.safetensors') for p in files):
        raise ValueError('Missing base weights')
    return files


def pair_snapshot(folders):
    return [{name: fingerprint(folder/name) for name in ('source.png', 'target.png', 'mask.png', 'edit.json')}
            for folder in folders]


def checkpoint_path(output):
    output = Path(output)
    return output.with_name('.' + output.name + '.resume.safetensors')


def seed_step(seed, step):
    import torch
    # A step-specific seed allows a retry to reconstruct the same random stream
    # without restoring device-specific RNG state. Cross-device numerics can differ.
    torch.manual_seed((seed + 1000003*(step+1)) % (2**63-1))


def pack(value, tensors):
    import torch
    if isinstance(value, torch.Tensor):
        key = str(len(tensors))
        tensors[key] = value.detach().cpu().contiguous().clone()
        return {'tensor': key}
    if isinstance(value, dict):
        return {'dict': [[k, pack(v, tensors)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return {'list': [pack(v, tensors) for v in value]}
    if value is None or type(value) in (int, float, str, bool):
        return value
    raise TypeError('Unsupported checkpoint field: ' + type(value).__name__)


def unpack(value, tensors):
    if isinstance(value, dict):
        if set(value) == {'tensor'}:
            return tensors[value['tensor']]
        if set(value) == {'dict'}:
            return {k: unpack(v, tensors) for k, v in value['dict']}
        if set(value) == {'list'}:
            return [unpack(v, tensors) for v in value['list']]
        raise ValueError('Invalid checkpoint structure')
    return value


class Checkpoint:
    def __init__(self, path, identity, total, interval=10):
        if total < 1 or interval < 1:
            raise ValueError('Invalid checkpoint schedule')
        self.path = Path(path)
        self.identity = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                                   allow_nan=False).encode()).hexdigest()
        self.total, self.interval = total, interval

    def save(self, model, optimizer, losses, policy=None):
        from safetensors.torch import save_file
        if not losses or len(losses) > self.total or not all(math.isfinite(x) for x in losses):
            raise ValueError('Invalid checkpoint progress')
        weights = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if not weights:
            raise ValueError('No trainable parameters')
        tensors = {}
        state = pack({'weights': weights, 'optimizer': optimizer.state_dict()}, tensors)
        meta = dict(schema=1, identity=self.identity, total=self.total, losses=losses,
                    policy=policy, state=state)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix='.checkpoint-', dir=self.path.parent)
        os.close(fd)
        try:
            save_file(tensors, tmp, metadata={'checkpoint': json.dumps(meta, allow_nan=False)})
            with open(tmp, 'rb') as f:
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            # POSIX directory flush; Windows does not support this operation.
            if os.name == 'posix':
                fd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def restore(self, model, optimizer):
        import torch
        from safetensors import safe_open
        if not self.path.exists():
            return []
        with safe_open(str(self.path), framework='pt', device='cpu') as f:
            meta = json.loads(f.metadata()['checkpoint'])
            if (meta.get('schema') != 1 or meta.get('identity') != self.identity
                    or meta.get('total') != self.total):
                raise ValueError('Checkpoint model, data or settings mismatch')
            losses = meta['losses']
            if not 1 <= len(losses) <= self.total or not all(math.isfinite(x) for x in losses):
                raise ValueError('Invalid checkpoint progress')
            state = unpack(meta['state'], {k: f.get_tensor(k) for k in f.keys()})
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if params.keys() != state['weights'].keys() or any(p.shape != state['weights'][n].shape for n,p in params.items()):
            raise ValueError('Checkpoint trainable parameter mismatch')
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state['weights'][n])
        optimizer.load_state_dict(state['optimizer'])
        print(f'Resumed {len(losses)}/{self.total} optimizer steps', flush=True)
        return losses

    def maybe_save(self, model, optimizer, losses, policy=None):
        if len(losses) == self.total or len(losses) % self.interval == 0:
            self.save(model, optimizer, losses, policy)
