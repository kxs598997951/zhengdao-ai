"""Experimental NF4 training admission; estimates are not measured peaks."""
from dataclasses import dataclass, asdict
from contextlib import nullcontext


def estimate(weight_gib, free_ram, free_vram):
    if weight_gib <= 0:
        raise ValueError("Invalid weight size")
    # Conservative allowance for unquantized vision/embedding layers and activations.
    return free_ram >= weight_gib + 1.5 and free_vram >= weight_gib * 0.40 + 2.0


@dataclass(frozen=True)
class NF4Plan:
    device: str = "cuda:0"
    precision: str = "bfloat16"
    quantization: str = "nf4"
    activation_offload: bool = True

    def dtype(self):
        import torch
        return getattr(torch, self.precision)

    def saved_tensors(self):
        import torch
        return torch.autograd.graph.save_on_cpu(pin_memory=False)

    def status(self):
        return asdict(self)


def select(base):
    import torch
    from .hardware import probe
    from .adaptive_training import vision_footprint
    if not torch.cuda.is_available():
        raise ValueError("NF4 实验训练目前仅支持 NVIDIA CUDA。")
    hw = probe()
    if not estimate(vision_footprint(base).resident_gib, hw.free_ram, hw.free_vram or 0):
        raise ValueError("NF4 训练资源估算不足；尚未加载模型。")
    try:
        import bitsandbytes as bnb
        # Actual quantized forward/backward kernel, not just package import.
        layer = bnb.nn.Linear4bit(64, 64, bias=False, quant_type="nf4",
                                  compute_dtype=torch.float16).to("cuda:0")
        x = torch.ones((1,64), device="cuda:0", dtype=torch.float16, requires_grad=True)
        layer(x).float().mean().backward()
        if x.grad is None or not torch.isfinite(x.grad).all():
            raise RuntimeError("NF4 kernel gradient invalid")
        del x, layer
        torch.cuda.empty_cache()
    except (ImportError, RuntimeError, OSError, NotImplementedError) as exc:
        raise ValueError("NF4 CUDA 运算检查失败："+str(exc)) from exc
    return NF4Plan(precision="bfloat16" if torch.cuda.is_bf16_supported() else "float16")
