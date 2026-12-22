"""Experimental weight-only INT8 linear layer; not enabled in SDXL by default."""
import torch
from torch import nn
from torch.nn import functional as F


class Int8Linear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        if weight.ndim != 2 or not weight.is_floating_point() or not torch.isfinite(weight).all():
            raise ValueError('Invalid linear weight')
        if bias is not None and (bias.shape != (weight.shape[0],) or not torch.isfinite(bias).all()):
            raise ValueError('Invalid linear bias')
        w = weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        self.register_buffer('qweight', (w / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer('scale', scale)
        self.register_buffer('bias', None if bias is None else bias.detach().clone())
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]

    def forward(self, x):
        weight = (self.qweight.float() * self.scale.float()).to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, weight, bias)

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers())


def quantize_attention(model):
    """Replace only standard attention projections on a disposable CPU model."""
    names = ('to_q', 'to_k', 'to_v', 'to_out.0')
    count = before = after = 0
    for name in [name for name, _ in model.named_modules()]:
        layer = model.get_submodule(name) if name else model
        if type(layer) is not nn.Linear or not any(name.endswith('.'+n) or name == n for n in names):
            continue
        if layer.weight.device.type != 'cpu' or layer.weight.dtype != torch.float16:
            raise ValueError('Expected CPU FP16 attention weights')
        if layer.weight.numel() < 4096:
            continue
        q = Int8Linear(layer.weight, layer.bias).eval()
        old = sum(p.numel()*p.element_size() for p in layer.parameters())
        if q.storage_bytes() >= old:
            continue
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model, child, q)
        count += 1
        before += old
        after += q.storage_bytes()
    if not count:
        raise ValueError('No eligible attention projections')
    return {'layers': count, 'before_bytes': before, 'after_bytes': after}
