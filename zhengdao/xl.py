"""Offline SDXL inpainting. All non-editable pixels are restored by the caller."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .hardware import schedule, probe
from .image_budget import canvas_size
from .xl_retry import retry_stage, StageError
from .xl_disk import check_space, install_hooks
from .xl_stream import load_disk_unet

XL_FILES = ("model_index.json", "scheduler/scheduler_config.json",
            "text_encoder/model.fp16.safetensors", "text_encoder_2/model.fp16.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors",
            "text_encoder/config.json", "text_encoder_2/config.json", "unet/config.json", "vae/config.json",
            "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
            "tokenizer_2/vocab.json", "tokenizer_2/merges.txt", "tokenizer_2/tokenizer_config.json")
VISION_GROUP = "qwen4"
VISION_FILES = ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")


def model_inputs(rgb, mask, compact=False):
    h, w = mask.shape
    nw, nh, pw, ph, scale = canvas_size(w, h, compact)
    x, y = (pw-nw)//2, (ph-nh)//2
    image = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(mask.astype(np.float32), (nw, nh),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST) > 0
    if not m.any():
        raise ValueError("选区过小，请检查遮罩。")
    image = cv2.copyMakeBorder(image, y, ph-nh-y, x, pw-nw-x, cv2.BORDER_REFLECT_101)
    m = cv2.copyMakeBorder(m.astype(np.uint8)*255, y, ph-nh-y, x, pw-nw-x, cv2.BORDER_REPLICATE)
    return Image.fromarray(image), Image.fromarray(m), (x, y, x+nw, y+nh)


def edit_policy(resources, adapter=None, mode="full"):
    # Disk streaming avoids materializing the ~4.78 GiB UNet in host RAM.
    # Reserve 6 GiB for text encoders, VAE, worker and OS. No LoRA on disk.
    if (resources.device == "cuda" and resources.total_ram >= 15
            and (resources.free_vram or 0) >= 2.5 and 6 <= resources.free_ram < 7.5
            and not adapter and mode in ("full", "disk", "disk_compact")):
        return "disk"
    if (resources.device == "cuda" and resources.total_ram >= 15
            and not adapter and resources.free_ram < 7.5 and mode in ("full", "disk", "disk_compact")):
        raise ValueError(f"SDXL 磁盘卸载需要可用内存 6 GiB 和空闲显存 2.5 GiB，当前为 {resources.free_ram:.2f} / {resources.free_vram or 0:.2f} GiB。请释放资源后重新点击高质量编辑。")
    return schedule(resources, retry=mode != "full")


class XL:
    def __init__(self, path, adapter=None):
        self.path = Path(path)
        self.adapter = adapter
        self.policies = []

    def generate(self, rgb, mask, prompt, negative, seed, *, disk_only=False):
        from .isolated import run_stage
        self.policies = []
        def attempt(mode):
            self.policies.append("attempt:" + mode)
            return run_stage("zhengdao.xl_worker", {
                "path": str(self.path.resolve()), "adapter": str(Path(self.adapter).resolve()) if self.adapter else None,
                "prompt": prompt, "negative": negative, "seed": seed, "mode": mode
            }, {"rgb": rgb, "mask": mask})
        import os
        # Explicit experimental comparison only; normal editing stays FP16.
        if os.environ.get('ZHENGDAO_EXPERIMENTAL_INT8') == '1':
            report, result = attempt('int8')
        elif disk_only:
            report, result = retry_stage(attempt, modes=('disk', 'disk_compact'))
        else:
            report, result = retry_stage(attempt)
        self.policies.extend(report["policies"])
        if result is None or result.shape != rgb.shape or result.dtype != np.uint8:
            raise ValueError("模型子进程返回了无效图像。")
        return result

    def _generate_local(self, rgb, mask, prompt, negative, seed, mode='full', offload_dir=None):
        self.policies = []

        def sample(policy):
            import torch
            from diffusers import StableDiffusionXLInpaintPipeline
            resources = probe()
            if mode == 'int8' and (resources.device != 'cuda' or self.adapter):
                raise ValueError('实验性 INT8 仅支持 CUDA 基础模型，暂不支持 LoRA。')
            if mode in ('disk', 'disk_compact'):
                if resources.device != 'cuda' or offload_dir is None:
                    raise StageError('磁盘卸载当前仅支持 CUDA 子进程。', resource=True)
                if self.adapter:
                    raise StageError('流式磁盘卸载暂不支持 LoRA；继续尝试其他策略。', resource=True)
                try:
                    check_space(self.path, Path(offload_dir).parent)
                except RuntimeError as exc:
                    raise StageError(str(exc), resource=True) from exc
            compact = mode in ('compact', 'disk_compact')
            image, matte, crop = model_inputs(rgb, mask, compact=compact)
            self.policies.append(f"{mode}:{policy}:{image.width}x{image.height}")
            print(f"SDXL {policy}: {image.width}x{image.height}; RAM {resources.free_ram:.2f} GiB; VRAM {resources.free_vram}", flush=True)
            components = {}
            if mode in ('disk', 'disk_compact'):
                components['unet'] = load_disk_unet(self.path, offload_dir, torch.device('cuda:0'))
            pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
                str(self.path), variant="fp16", torch_dtype=torch.float16,
                local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True, **components)
            if pipe.unet.config.in_channels != 9:
                raise ValueError("需要 SDXL 9 通道专用修补模型。")
            if self.adapter:
                pipe.load_lora_weights(str(self.adapter), local_files_only=True, use_safetensors=True,
                                       weight_name="pytorch_lora_weights.safetensors")
            if mode == 'int8':
                from .xl_quant import quantize_attention
                stats = quantize_attention(pipe.unet)
                self.policies.append(f"experimental-int8:{stats['layers']}:{stats['before_bytes']}->{stats['after_bytes']}")
                print('INT8 attention:', stats, flush=True)
            pipe.enable_vae_tiling()
            pipe.enable_vae_slicing()
            if mode in ("disk", "disk_compact"):
                install_hooks(pipe, offload_dir, torch.device("cuda:0"), unet_ready=True)
            elif mode == "int8":
                from accelerate import cpu_offload
                for module in (pipe.unet, pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
                    cpu_offload(module, execution_device=torch.device("cuda:0"), offload_buffers=True)
            elif policy == "model":
                pipe.enable_model_cpu_offload()
            elif policy == "sequential":
                pipe.enable_sequential_cpu_offload()
            else:
                pipe.to("mps")
            pipe.set_progress_bar_config(disable=True)
            try:
                with torch.inference_mode():
                    result = pipe(image=image, mask_image=matte, height=image.height, width=image.width,
                                  prompt=prompt, negative_prompt=negative, strength=0.99,
                                  num_inference_steps=36, guidance_scale=5.5,
                                  generator=torch.Generator(device="cpu").manual_seed(seed),
                                  output_type="np").images[0]
                if not np.isfinite(result).all() or result.shape != (image.height, image.width, 3):
                    raise ValueError("生成结果无效，请检查显卡精度支持。")
                out = Image.fromarray(np.rint(result.clip(0, 1)*255).astype(np.uint8)).crop(crop)
                return np.asarray(out.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.LANCZOS))
            finally:
                if mode not in ('disk', 'disk_compact', 'int8'):
                    pipe.maybe_free_model_hooks()
                # Disk mappings are released on worker exit, before parent cleanup.

        if mode not in ('full', 'offload', 'disk', 'compact', 'disk_compact', 'int8'):
            raise ValueError('Invalid SDXL retry mode')
        resources = probe()
        try:
            policy = edit_policy(resources, self.adapter, mode)
        except ValueError as exc:
            raise StageError(str(exc), resource=resources.device in ("cuda", "mps")) from exc
        if policy == "disk":
            if mode != "disk_compact":
                mode = "disk"
            print("可用内存偏低，尝试 SDXL 磁盘卸载（实验性，速度较慢）。", flush=True)
            try:
                return sample(policy)
            except Exception as exc:
                # Other modes need more RAM. Do not hide a disk space/OOM error behind their gates.
                from .xl_retry import resource_failure
                if resource_failure(exc):
                    raise StageError(f"低内存磁盘卸载失败：{exc}", resource=True) from exc
                raise
        return sample(policy)

