"""Measure actual trainable parameter changes, including resumed runs."""
import hashlib


def parameter_digest(model):
    import torch
    h = hashlib.sha256()
    count = 0
    for name, p in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not p.requires_grad:
            continue
        value = p.detach().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise ValueError('训练参数存在非有限值')
        h.update(repr((name, tuple(value.shape), str(value.dtype))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        count += value.numel()
    if not count:
        raise ValueError('没有可训练参数')
    return dict(sha256=h.hexdigest(), elements=count)


def require_change(before, after):
    if before['elements'] != after['elements'] or before['sha256'] == after['sha256']:
        raise ValueError('未证明实际训练参数发生有效变化')
    return dict(before=before, after=after, changed=True)
