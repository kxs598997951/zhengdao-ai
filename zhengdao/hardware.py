"""Resources are measured at the start of each phase. No smaller model fallback."""
import gc
import platform
from dataclasses import asdict, dataclass

GIB = 1024**3


@dataclass(frozen=True)
class Resources:
    device: str
    name: str
    total_ram: float
    free_ram: float
    total_vram: float | None = None
    free_vram: float | None = None

    def status(self):
        return asdict(self)


def probe():
    import psutil
    mem = psutil.virtual_memory()
    ram = (round(mem.total/GIB, 2), round(mem.available/GIB, 2))
    import torch
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        return Resources("cuda", torch.cuda.get_device_name(), *ram,
                         round(total/GIB, 2), round(free/GIB, 2))
    if torch.backends.mps.is_available():
        # Unified memory is not a second independent RAM budget.
        return Resources("mps", "Apple Metal", *ram)
    return Resources("cpu", platform.processor() or "CPU", *ram)


def probe_isolated():
    """Avoid importing torch into the long-lived UI process just for a status check."""
    import json
    import subprocess
    import sys
    raw = subprocess.check_output([sys.executable, "-c",
        "import json; from zhengdao.hardware import probe; print(json.dumps(probe().status()))"],
        text=True, encoding="utf-8", timeout=45)
    return Resources(**json.loads(raw.strip().splitlines()[-1]))


def schedule(resources, retry=False):
    """Reserve memory for the OS, source image and decoded model buffers."""
    if resources.device == "cuda":
        if resources.free_ram < 7.5 or resources.free_vram < 2.5:
            raise ValueError(f"SDXL 当前可用内存 {resources.free_ram:.2f} GiB、空闲显存 {resources.free_vram:.2f} GiB；现有安全门槛为 7.5 / 2.5 GiB。")
        if retry or resources.free_vram < 8.5:
            return "sequential"
        return "model"
    if resources.device == "mps":
        if resources.free_ram < 10:
            raise ValueError("Metal 目前可用统一内存不足 10 GiB。请释放内存，或手动选择基础模式。")
        return "mps"
    raise ValueError("高质量模式需 CUDA 或 Apple Metal。请检查 PyTorch 和驱动，或手动选择基础模式。")


def release():
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def recover_oom(run, cleanup=release, inspect=probe):
    # Leave the except block before cleanup. A traceback holds tensors alive.
    for retry in (False, True):
        resources = inspect()
        policy = schedule(resources, retry)
        try:
            return run(policy)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() and type(exc).__name__ != "OutOfMemoryError":
                raise
        finally:
            cleanup()
    raise ValueError("SDXL 显存不足，释放后同型号、同尺寸重试仍失败。请关闭占用较高的应用再试。")
