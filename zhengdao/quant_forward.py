"""Bound temporary dequantization by output-channel blocks."""
import torch
from torch.nn import functional as F


def blocked_linear(x, qweight, scale, bias=None, block_rows=256):
    if block_rows < 1 or qweight.ndim != 2 or scale.shape != (qweight.shape[0], 1):
        raise ValueError('Invalid quantized linear dimensions')
    if x.shape[-1] != qweight.shape[1]:
        raise ValueError('Invalid input features')
    # Inference only: avoid retaining all dequantized weights for autograd.
    with torch.no_grad():
        result = x.new_empty((*x.shape[:-1], qweight.shape[0]))
        for start in range(0, qweight.shape[0], block_rows):
            end = min(start + block_rows, qweight.shape[0])
            weight = (qweight[start:end].float() * scale[start:end].float()).to(x.dtype)
            b = None if bias is None else bias[start:end].to(x.dtype)
            result[..., start:end] = F.linear(x, weight, b)
            del weight, b
        return result
