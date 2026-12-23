"""Explicit offline SDXL UNet LoRA training from user-accepted inpainting pairs."""
import argparse
import json
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .core import bounds, load_image_file, load_mask
from .hardware import release
from .train_memory import verify_lora_update, optimizer_for
from .adaptive_training import generation_footprint, run_adaptive
from .quality import protected_equal
from .training_schedule import epoch_indices, training_budget, LatentCache
from .accumulation import windows, updates
from .checkpoint import Checkpoint, checkpoint_path, tree_snapshot, pair_snapshot, seed_step, fingerprint
from .generation_replay import snapshot, parent_snapshot, restore_adapter, WEIGHT
from .parameter_evidence import parameter_digest, require_change
from .generation_objective import inpaint_loss
from .generation_alignment import aligned_crop
from .generation_condition import condition
from .generation_eval import measure, compare
from .generation_weights import verify_saved


def read_pair(folder, side):
    """Letterbox a common crop so source, target and binary mask stay aligned."""
    import torch
    record = json.loads((folder/"edit.json").read_text(encoding="utf-8"))
    prompt = record["attempts"][record["selected"]]["prompt"]
    source = load_image_file(folder/"source.png").rgb
    target = load_image_file(folder/"target.png").rgb
    mask = load_mask((folder/"mask.png").read_bytes(), source.shape[1::-1])
    return (prompt, *aligned_crop(source, target, mask, side))


def fit(unet, scheduler, samples, steps, device, dtype, output, rank=4, seed=42, plan=None, checkpoint=None, parent=None, accumulation=1, holdout_samples=None):
    import torch
    from contextlib import nullcontext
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
    if parent is not None:
        restore_adapter(unet, parent)
    initial = parameter_digest(unet)
    before = measure(unet, scheduler, holdout_samples, device, dtype, seed) if holdout_samples is not None else None
    optimizer = optimizer_for(params)
    losses = checkpoint.restore(unet, optimizer) if checkpoint else []
    for step, group in enumerate(windows(epoch_indices(len(samples), steps, seed), accumulation)):
        if step < len(losses):
            continue
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for j,index in enumerate(group):
            seed_step(seed, step*accumulation+j)
            target, visible, mask, embedding, pooled, times = (
                x.to(device=device, dtype=dtype) for x in samples[index])
            noise = torch.randn_like(target)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device)
            with plan.saved_tensors() if plan else nullcontext():
                loss = inpaint_loss(unet, scheduler, (target, visible, mask, embedding, pooled, times), noise, t)
                (loss/len(group)).backward()
            total += loss.item()/len(group)
            del loss, noise, t, target, visible, mask, embedding, pooled, times
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
        optimizer.zero_grad(set_to_none=True)
        if checkpoint:
            checkpoint.maybe_save(unet, optimizer, losses, plan.status() if plan else None)
        print(f"{step+1}/{updates(steps,accumulation)} loss={losses[-1]:.6f}", flush=True)
    evidence = require_change(initial, parameter_digest(unet))
    peft_weights = get_peft_model_state_dict(unet)
    verify_lora_update(peft_weights)
    weights = convert_state_dict_to_diffusers(peft_weights)
    output.mkdir(parents=True, exist_ok=False)
    StableDiffusionXLInpaintPipeline.save_lora_weights(output, unet_lora_layers=weights, safe_serialization=True)
    evidence['serialized_weights'] = verify_saved(output/WEIGHT, weights)
    if before is not None:
        evidence['holdout_denoising'] = compare(before, measure(unet, scheduler, holdout_samples, device, dtype, seed))
    return losses, evidence


def train(args):
    return run_adaptive(generation_footprint(args.models/"sdxl"), lambda plan: train_attempt(args, plan))


def train_attempt(args, plan):
    import torch
    from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline, UNet2DConditionModel
    if args.output.exists():
        raise ValueError("输出目录已存在，请指定新目录。")
    if args.corpus is not None:
        # Do not silently mix accepted edits with a held-out corpus: those edits
        # may have been created from evaluation photos.
        folders = sorted(f for f in (args.corpus/"train").glob("*/")
                         if not f.name.startswith(".") and (f/"edit.json").is_file())
    else:
        folders = sorted(f for f in (args.personal_dir/"accepted").glob("*/")
                         if not f.name.startswith(".") and (f/"edit.json").is_file())
    parent = getattr(args, 'parent', None)
    if parent and (args.corpus is None or args.epochs is None):
        raise ValueError('续训必须使用独立语料库及完整轮次。')
    count, steps = training_budget(len(folders), args.steps, args.epochs)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.shuffle(folders)
    folders = folders[:count]
    base_files = tree_snapshot(args.models/"sdxl")
    data_files = pair_snapshot(folders)
    holdout = sorted(f for f in (args.corpus/'holdout').glob('*/') if (f/'edit.json').is_file()) if args.corpus else []
    history = snapshot(folders, holdout) if args.corpus else None
    parent_files = parent_snapshot(parent, base_files, history) if parent else None
    identity = dict(parent=parent_files, replay=history, kind="sdxl", base=base_files, data=data_files, steps=steps, seed=args.seed,
                    side=args.side, rank=4, recipe=4, accumulation=args.accumulation)
    checkpoint = Checkpoint(checkpoint_path(args.output), identity, updates(steps,args.accumulation))
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="zhengdao-latents-", dir=args.cache_dir) as cache_dir, \
         tempfile.TemporaryDirectory(prefix=".generation-stage-", dir=args.output.parent) as stage_dir:
        samples = LatentCache(Path(cache_dir)/"cache")
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            str(args.models/"sdxl"), variant="fp16", torch_dtype=plan.dtype(),
            local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True, unet=None)
        scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        preparation = torch.device(plan.preparation_device)
        pipe.text_encoder.to(preparation).eval()
        pipe.text_encoder_2.to(preparation).eval()
        pipe.vae.to(device=preparation, dtype=torch.float32).eval()
        pipe.enable_vae_tiling()
        for i, folder in enumerate(folders, 1):
            seed_step(args.seed, -i)
            samples.append(condition(pipe, read_pair(folder, args.side), preparation))
            print(f"precompute {i}/{count}", flush=True)
        holdout_samples = LatentCache(Path(cache_dir)/"holdout") if holdout else None
        for i, folder in enumerate(holdout, 1):
            seed_step(args.seed, -len(folders)-i)
            holdout_samples.append(condition(pipe, read_pair(folder, args.side), preparation))
        del pipe
        release()
        # Do not keep the 5 GiB UNet resident during text/VAE preprocessing.
        unet = UNet2DConditionModel.from_pretrained(
            str(args.models/"sdxl"/"unet"), variant="fp16",
            torch_dtype=plan.dtype(), local_files_only=True,
            use_safetensors=True, low_cpu_mem_usage=True)
        device = torch.device(plan.device)
        stage = Path(stage_dir)/"candidate"
        torch.manual_seed(args.seed)
        losses, evidence = fit(unet, scheduler, samples, steps, device, plan.dtype(), stage, seed=args.seed,
                     plan=plan, checkpoint=checkpoint, parent=parent, accumulation=args.accumulation, holdout_samples=holdout_samples)
        if base_files != tree_snapshot(args.models/"sdxl") or data_files != pair_snapshot(folders):
            raise ValueError("训练期间基础模型或素材发生变化。")
        if history is not None and history != snapshot(folders, holdout):
            raise ValueError('训练或留出样本已变化。')
        if parent and parent_files != parent_snapshot(parent, base_files, history):
            raise ValueError('父权重已变化。')
        summary = dict(parent_snapshot=parent_files, replay_snapshot=history,
                       adapter_sha256=fingerprint(stage/WEIGHT), parameter_evidence=evidence, status="candidate_unverified", steps=steps, epochs=args.epochs,
                       side=args.side, samples=len(samples), seed=args.seed, losses=losses,
                       training_policy=plan.status(), checkpoint_identity=checkpoint.identity,
                       base_snapshot=base_files, training_pairs=data_files,
                       base="diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
        (stage/"training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.output.exists():
            raise ValueError("禁止覆盖旧候选权重。")
        stage.rename(args.output)
        checkpoint.path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent.parent/"models")
    parser.add_argument("--personal-dir", type=Path, help="个人学习数据根目录（默认自动解析）")
    parser.add_argument("--corpus", type=Path, help="Prepared corpus root; holdout is never loaded")
    parser.add_argument("--parent", type=Path, help="继承同一基础模型的历史生成适配器")
    parser.add_argument("--output", required=True, type=Path)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="随机抽样训练，默认 60 步")
    budget.add_argument("--epochs", type=int, help="每轮覆盖全部训练样本")
    parser.add_argument("--cache-dir", type=Path, help="本地临时潜变量缓存父目录")
    parser.add_argument("--side", choices=(512, 640, 768), default=512, type=int)
    parser.add_argument("--accumulation", type=int, choices=range(1,65), default=4)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    try:
        from .storage import data_root, configure_cache, stage_root
        configure_cache()
        if args.corpus is None:
            args.personal_dir = data_root(explicit=args.personal_dir, models=args.models)
        if args.cache_dir is None:
            args.cache_dir = stage_root()
        train(args)
    except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
        parser.exit(1, f"训练未完成：{exc}\n")


if __name__ == "__main__":
    main()
