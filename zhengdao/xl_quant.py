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
        # Per-output-channel symmetric quantization. FP32 scales avoid FP16 underflow.
        w = weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        self.register_buffer('qweight', (w / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer('scale', scale)
        self.register_buffer('bias', None if bias is None else bias.detach().clone())

    def forward(self, x):
        # Only the current layer is dequantized; no persistent FP16 weight copy.
        weight = (self.qweight.float() * self.scale.float()).to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, weight, bias)

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers())
