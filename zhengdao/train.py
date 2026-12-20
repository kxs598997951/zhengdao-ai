"""Explicit offline SDXL UNet LoRA training from user-accepted inpainting pairs."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .core import bounds, load_image, load_mask
from .hardware import probe, release
from .quality import protected_equal


def read_pair(folder, side):
    """Letterbox a common crop so source, target and binary mask stay aligned."""
    import torch
    record = json.loads((folder/"edit.json").read_text(encoding="utf-8"))
    prompt = record["attempts"][record["selected"]]["prompt"]
    source = load_image((folder/"source.png").read_bytes()).rgb
    target = load_image((folder/"target.png").read_bytes()).rgb
    mask = load_mask((folder/"mask.png").read_bytes(), source.shape[1::-1])
    if not mask.any() or mask.all() or not protected_equal(source, target, mask):
        raise ValueError("样本遮罩或受保护区域不一致：" + folder.name)
    region = bounds(mask, max(160, min(mask.shape)//10))
    h, w = mask[region].shape
    scale = side/max(h, w)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (side-nw)//2, (side-nh)//2

    def resize(image, matte=False):
        transform = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST if matte else cv2.INTER_CUBIC
        pixel = cv2.resize(image[region], (nw, nh), interpolation=transform)
        return cv2.copyMakeBorder(pixel, y, side-nh-y, x, side-nw-x, cv2.BORDER_REFLECT_101)

    def rgb(image):
        return torch.from_numpy(resize(image)).permute(2, 0, 1)[None].float()/127.5 - 1

    matte = torch.from_numpy(resize(mask.astype(np.float32), True) > 0)[None, None].float()
    return prompt, rgb(target), rgb(source)*(1-matte), matte


def condition(pipe, pair, device):
    import torch
    from torch.nn.functional import adaptive_max_pool2d
    prompt, target, visible, matte = pair
    with torch.no_grad():
        encoded, _, pooled, _ = pipe.encode_prompt(prompt=prompt, device=device, do_classifier_free_guidance=False)
        def latent(image):
            sample = pipe.vae.encode(image.to(device)).latent_dist.sample()
            return (sample*pipe.vae.config.scaling_factor).cpu()
        target_latent = latent(target)
        context = latent(visible)
    mask = adaptive_max_pool2d(matte, target_latent.shape[-2:])
    side = target.shape[-1]
    return target_latent, context, mask, encoded.cpu(), pooled.cpu(), torch.tensor([[side, side, 0, 0, side, side]])


def fit(unet, scheduler, samples, steps, device, dtype, output, rank=4):
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict
    if unet.config.in_channels != 9 or scheduler.config.prediction_type != "epsilon":
        raise ValueError("仅支持对应版本的 SDXL 9 通道 epsilon 修补模型。")
    unet.requires_grad_(False)
    unet.to(device=device, dtype=dtype)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                               target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    unet.train()
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    for param in params:
        param.data = param.data.float()
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)
    losses = []
    for step in range(steps):
        if step % len(samples) == 0:
            random.shuffle(samples)
        target, visible, mask, embedding, pooled, times = (
            x.to(device=device, dtype=dtype) for x in samples[step % len(samples)])
        noise = torch.randn_like(target)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device)
        noisy = scheduler.add_noise(target, noise, t)
        model_input = torch.cat([noisy, mask, visible], dim=1)
        prediction = unet(model_input, t, encoder_hidden_states=embedding,
                          added_cond_kwargs={"text_embeds": pooled, "time_ids": times}).sample
        loss = (((prediction.float()-noise.float())**2)*mask).sum()/(mask.float().sum()*noise.shape[1])
        if not torch.isfinite(loss):
            raise ValueError("训练出现非有限损失，未保存权重。")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print(f"{step+1}/{steps} loss={losses[-1]:.6f}", flush=True)
    weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    if not any("lora.up" in k and v.count_nonzero().item() for k, v in weights.items()):
        raise ValueError("没有检测到有效的 LoRA 更新。")
    output.mkdir(parents=True, exist_ok=False)
    StableDiffusionXLInpaintPipeline.save_lora_weights(output, unet_lora_layers=weights, safe_serialization=True)
    return losses


def train(args):
    import torch
    from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline
    gpu = probe()
    if gpu.device != "cuda" or gpu.free_vram < 10 or gpu.free_ram < 8:
        raise ValueError("训练需至少 10 GiB 当前空闲 CUDA 显存和 8 GiB 可用内存。请先关闭编辑器。")
    if args.output.exists():
        raise ValueError("输出目录已存在，请指定新目录。")
    folders = sorted(f for f in (args.personal_dir/"accepted").glob("*/")
                     if not f.name.startswith(".") and (f/"edit.json").is_file())
    if args.corpus is not None:
        synthetic = sorted(f for f in (args.corpus/"train").glob("*/")
                           if (f/"edit.json").is_file())
        if not synthetic:
            raise ValueError("素材库没有可训练样本。请先运行 corpus。")
        folders.extend(synthetic)
    if not folders:
        raise ValueError("请先准备素材库或在工作台认可并保存训练样本。")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.shuffle(folders)
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        str(args.models/"sdxl"), variant="fp16", torch_dtype=torch.float16,
        local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    device = torch.device("cuda")
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pipe.vae.to(device=device, dtype=torch.float32)
    pipe.enable_vae_tiling()
    samples = [condition(pipe, read_pair(f, args.side), device) for f in folders[:args.steps]]
    unet = pipe.unet
    del pipe
    release()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    losses = fit(unet, scheduler, samples, args.steps, device, dtype, args.output)
    summary = dict(steps=args.steps, side=args.side, samples=len(samples), seed=args.seed, losses=losses,
                   base="diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
    (args.output/"training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent.parent/"models")
    parser.add_argument("--personal-dir", type=Path, default=Path.home()/".zhengdao-ai")
    parser.add_argument("--corpus", type=Path, help="Prepared corpus root; holdout is never loaded")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=60, type=int)
    parser.add_argument("--side", choices=(512, 640, 768), default=512, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if not 1 <= args.steps <= 500:
        parser.error("步数范围为 1–500。")
    try:
        train(args)
    except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
        parser.exit(1, f"训练未完成：{exc}\n")


if __name__ == "__main__":
    main()
