"""Optional disk-backed UNet inference; never modify source weights."""
import shutil
from pathlib import Path


def required_bytes(model_dir):
    files = list((Path(model_dir)/'unet').glob('*.fp16.safetensors'))
    if not files:
        raise ValueError('SDXL UNet 权重缺失。')
    return sum(p.stat().st_size for p in files) + 1024**3


def check_space(model_dir, directory):
    need = required_bytes(model_dir)
    free = shutil.disk_usage(directory).free
    if free < need:
        raise RuntimeError(f'磁盘卸载空间不足：需要 {need/1024**3:.2f} GiB，剩余 {free/1024**3:.2f} GiB。')


def install_hooks(pipe, directory, device, unet_ready=False):
    from accelerate import cpu_offload, disk_offload
    # Install hooks before inference, without combining conflicting pipeline hooks.
    if not unet_ready:
        disk_offload(pipe.unet, offload_dir=str(directory), execution_device=device)
    for module in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
        cpu_offload(module, execution_device=device, offload_buffers=True)
