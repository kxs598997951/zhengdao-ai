"""Shared adaptive training policies; keep model, data and objective fixed."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

GIB = 1024**3


@dataclass(frozen=True)
class TrainingPlan:
    device: str
    precision: str
    activation_offload: bool = False
    preparation_device: str = 'cpu'

    def status(self):
        return asdict(self)

    def dtype(self):
        import torch
        return getattr(torch, self.precision)

    def saved_tensors(self):
        if not self.activation_offload:
            return nullcontext()
        import torch
        return torch.autograd.graph.save_on_cpu(pin_memory=False)


@dataclass(frozen=True)
class Footprint:
    # Estimated BF16/FP16 resident frozen model and total loading footprint.
    resident_gib: float
    loading_gib: float

    def __post_init__(self):
        if not 0 < self.resident_gib <= self.loading_gib:
            raise ValueError('Invalid model footprint')


def weight_gib(paths):
    files = list(paths)
    if not files or any(not p.is_file() for p in files):
        raise ValueError('本地训练权重文件不完整。')
    return sum(p.stat().st_size for p in files)/GIB


def vision_footprint(base):
    size = weight_gib(Path(base).glob('*.safetensors'))
    return Footprint(size, size)


def generation_footprint(base):
    base = Path(base)
    files = list(base.rglob('*.fp16.safetensors'))
    resident = weight_gib(base.joinpath('unet').glob('*.fp16.safetensors'))
    preparation = weight_gib(p for p in files if 'unet' not in p.relative_to(base).parts)
    # VAE preparation uses FP32; allow its extra copy. UNet is loaded only afterwards.
    vae = weight_gib(base.joinpath('vae').glob('*.fp16.safetensors'))
    return Footprint(resident, max(resident, preparation + vae))


def plans(hw, footprint, cuda_bf16=True):
    """Admission estimates, not peak-memory guarantees. No fixed GPU model list."""
    r, load = footprint.resident_gib, footprint.loading_gib
    ram = hw.free_ram
    choices = []
    if hw.device == 'cuda':
        vram = hw.free_vram or 0
        precision = 'bfloat16' if cuda_bf16 else 'float32'
        multiplier = 1 if cuda_bf16 else 2
        # CPU preparation avoids keeping text encoders and VAE in VRAM.
        if ram >= load*multiplier + 1.5 and vram >= r*multiplier:
            if vram >= r*multiplier + 2:
                choices.append(TrainingPlan('cuda', precision, False, 'cuda'))
            if ram >= load*multiplier + 2:
                choices.append(TrainingPlan('cuda', precision, True, 'cpu'))
    elif hw.device == 'mps' and ram >= 2*load + 2:
        # Conservative FP32 Metal policy; CPU fallback uses the same architecture.
        choices.append(TrainingPlan('mps', 'float32', False, 'cpu'))
    if ram >= load + 2:
        choices.append(TrainingPlan('cpu', 'bfloat16'))
    if ram >= 2*load + 2:
        choices.append(TrainingPlan('cpu', 'float32'))
    return choices


def recoverable(exc):
    if isinstance(exc, MemoryError) or type(exc).__name__ == 'OutOfMemoryError':
        return True
    if not isinstance(exc, (RuntimeError, NotImplementedError)):
        return False
    msg = str(exc).lower()
    return any(s in msg for s in ('out of memory', 'not enough memory', "can't allocate memory",
                                   'cannot allocate memory', 'defaultcpuallocator',
                                   'not implemented for', 'not implemented on',
                                   'not supported on mps', 'not currently supported on the mps',
                                   'does not support bfloat16', 'not support bfloat16'))


def run_adaptive(footprint, attempt, *, inspect=None, cleanup=None, cuda_bf16=None, quantized=None):
    """Retry from original inputs after a resource/backend failure, never publish partial weights."""
    if inspect is None or cleanup is None:
        from .hardware import probe, release
        inspect = inspect or probe
        cleanup = cleanup or release
    if cuda_bf16 is None:
        import torch
        cuda_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    attempted, failures = set(), []
    tried_quantized = False
    while True:
        hw = inspect()
        available = [p for p in plans(hw, footprint, cuda_bf16) if p not in attempted]
        if quantized and not tried_quantized and hw.device == 'cuda' and not any(p.device=='cuda' for p in available):
            tried_quantized = True
            try:
                qplan = quantized()
            except ValueError as exc:
                failures.append(str(exc))
            else:
                available.insert(0,qplan)
        if not available:
            reason = '; '.join(failures) or '所有策略的估算资源均不足'
            raise RuntimeError('相同模型训练未完成：' + reason)
        plan = available[0]
        attempted.add(plan)
        print('training policy:', plan.status(), flush=True)
        try:
            result = attempt(plan)
        except BaseException as exc:
            if not recoverable(exc):
                try:
                    cleanup()
                except Exception as cleanup_error:
                    print('training cleanup failed:', cleanup_error, flush=True)
                raise
            failures.append(f'{plan.device}/{plan.precision}/offload={plan.activation_offload}: {exc}')
        else:
            cleanup()
            try:
                print('training resources after cleanup:', inspect().status(), flush=True)
            except Exception as exc:
                print('resource probe failed:', exc, flush=True)
            return result
        # Outside except: release traceback-held tensors before measuring again.
        cleanup()
