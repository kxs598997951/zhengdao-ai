"""Conservative llama.cpp CUDA offload candidates; CPU remains available."""
import subprocess
from pathlib import Path


def free_cuda_mib():
    try:
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                       "--format=csv,noheader,nounits"], text=True, timeout=5)
        # llama.cpp may select a different GPU on multi-GPU systems; use minimum.
        return min(int(line.strip()) for line in raw.splitlines() if line.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def candidates(binary, model_bytes, mmproj_bytes, free_mib):
    binary = Path(binary)
    cuda = binary.parent.parent/"runtime-cuda"/binary.name
    if cuda.is_file() and free_mib >= 1800:
        # Reserve space for vision encoder, context/KV and compute buffers.
        budget = max(0, free_mib*1024**2 - mmproj_bytes - 1536*1024**2)
        if budget >= model_bytes:
            yield cuda, 99
        elif budget >= model_bytes*0.65:
            yield cuda, 16
        if budget >= model_bytes*0.25:
            yield cuda, 8
    yield binary, 0
