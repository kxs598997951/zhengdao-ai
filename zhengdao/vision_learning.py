"""Offline Qwen3-VL supervised LoRA; reviewed labels only, no auto deployment."""
import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageOps
from .adaptive_training import vision_footprint, run_adaptive
from .checkpoint import Checkpoint, checkpoint_path, seed_step
from .replay import snapshot, require_corrected_history
from .training_schedule import epoch_indices
from .accumulation import windows, updates
from .semantic_tasks import TASKS, task_spec, validate_task_answer, validate_image_count


def load_dataset(manifest):
    """JSONL: split, group, task, question, images, answer, reviewed=true."""
    root = manifest.resolve().parent
    rows = {"train": [], "holdout": []}
    owners = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        split, group, task = r["split"], r["group"], r["task"]
        if (split not in rows or not isinstance(group, str) or not group.strip()
                or not isinstance(task, str) or task not in TASKS or r.get("reviewed") is not True
                or not isinstance(r["question"], str) or not r["question"].strip()):
            raise ValueError("需要人工复核的视觉任务标签、明确分组及训练/留出划分。")
        validate_task_answer(task, r["answer"])
        if 'automatic_review' in r:
            from .label_audit import validate_evidence
            field=task.removeprefix('photo_field_')
            if not task.startswith('photo_field_') or r.get('review_revision') is not None:
                raise ValueError('无效自动审核监督')
            validate_evidence(r['automatic_review'],field,r['answer'][field],r['source_digest'])
        items = r["images"]
        if not isinstance(items, list):
            raise ValueError("图像清单必须为列表。")
        validate_image_count(task, len(items))
        keys = ["group:" + group]
        for item in items:
            p = (root / item["path"]).resolve(strict=True)
            if root not in p.parents or not p.is_file() or not item["label"].strip():
                raise ValueError("图像必须位于清单目录内。")
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                keys.append("image:" + hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
            if "automatic_review" in r and keys[-1] != "image:" + r["source_digest"]:
                raise ValueError("自动审核原图指纹不一致")
            item["path"] = str(p)
        for key in keys:
            if owners.setdefault(key, split) != split:
                raise ValueError("训练/留出集存在同组或相同解码图像泄漏。")
        rows[split].append(r)
    if not all(rows.values()):
        raise ValueError("必须同时具备训练集和独立留出集。")
    return rows


def messages(row, include_answer=False):
    content = [{"type": "text", "text": row["question"]}]
    for item in row["images"]:
        with Image.open(item["path"]) as im:
            photo = ImageOps.exif_transpose(im).convert("RGB")
            photo.thumbnail((768, 768), Image.Resampling.LANCZOS)
        content.extend([{"type": "text", "text": item["label"]}, {"type": "image", "image": photo}])
    result = [{"role": "system", "content": task_spec(row["task"]).system},
              {"role": "user", "content": content}]
    if include_answer:
        result.append({"role": "assistant", "content": json.dumps(row["answer"], ensure_ascii=False)})
    return result


def encode(processor, conversation, generation, max_tokens):
    batch = processor.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                         return_tensors="pt", add_generation_prompt=generation)
    if batch["input_ids"].shape[1] > max_tokens:
        raise ValueError("样本超过视觉上下文预算；不静默截断答案或图像。")
    if "pixel_values" not in batch or "image_grid_thw" not in batch:
        raise ValueError("处理器未提供多模态图像输入。")
    return batch


def assistant_batch(processor, row, max_tokens):
    import torch
    full = messages(row, True)
    prompt = encode(processor, full[:-1], True, max_tokens)
    batch = encode(processor, full, False, max_tokens)
    n = prompt["input_ids"].shape[1]
    ids = batch["input_ids"]
    if n >= ids.shape[1] or not torch.equal(ids[:, :n], prompt["input_ids"]):
        raise ValueError("聊天模板前缀不一致，拒绝错误监督。")
    labels = ids.clone()
    labels[:, :n] = -100
    labels[batch["attention_mask"] == 0] = -100
    if not (labels != -100).any():
        raise ValueError("没有助手监督 token。")
    batch["labels"] = labels
    return batch


def fit(model, batches, steps, device, seed=42, plan=None, checkpoint=None, accumulation=1):
    import torch
    from contextlib import nullcontext
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("没有可训练参数。")
    optimizer = torch.optim.AdamW(params, lr=5e-5)
    model.train()
    losses = checkpoint.restore(model, optimizer) if checkpoint else []
    changed = bool(losses)
    for i, group in enumerate(windows(epoch_indices(len(batches), steps, seed), accumulation)):
        if i < len(losses):
            continue
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for j, index in enumerate(group):
            seed_step(seed, i*accumulation+j)
            batch = {k: v.to(device) for k, v in batches[index]().items()}
            with plan.saved_tensors() if plan else nullcontext():
                loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise ValueError("非有限训练损失，禁止保存权重。")
                (loss/len(group)).backward()
            total += loss.item()/len(group)
            del batch, loss
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if norm.item() > 0:
            changed = True
        optimizer.step()
        losses.append(total)
        if checkpoint and changed:
            checkpoint.maybe_save(model, optimizer, losses, plan.status() if plan else None)
    if not changed:
        raise ValueError("未观察到有效梯度，禁止保存权重。")
    return losses


def runtime(base, adapter=None, training=False, rank=8, *, plan):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen3_vl":
        raise ValueError("需要本地原始 Qwen3-VL Safetensors 权重，不能用 GGUF 训练。")
    device = torch.device(plan.device)
    processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    options = dict(local_files_only=True, use_safetensors=True, trust_remote_code=False,
                   torch_dtype=plan.dtype(), low_cpu_mem_usage=True)
    quantized = getattr(plan, "quantization", None) == "nf4"
    if quantized:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        options.update(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=plan.dtype()),
            device_map={"": 0})
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(base), **options)
    if not quantized:
        model = model.to(device)
    model.requires_grad_(False)
    if quantized and training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                   gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=training, local_files_only=True)
    elif training:
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank*2,
                    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"))
    if training:
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, processor, device


def train(args, rows):
    from .resume_policy import saved_quantization, select_quantized
    from .vision_nf4 import select
    exists, mode = saved_quantization(args.output)
    def quantized():
        return select_quantized(args.output, lambda: select(args.base))
    if getattr(args, "nf4", False) or (exists and mode == "nf4"):
        return train_attempt(args, rows, quantized())
    return run_adaptive(vision_footprint(args.base), lambda plan: train_attempt(args, rows, plan),
                        quantized=quantized)


def train_attempt(args, rows, plan):
    from .resume_policy import require_compatible
    require_compatible(args.output, getattr(plan, 'quantization', None))
    import torch
    from .vision_validation import base_snapshot, data_snapshot, adapter_snapshot, verify_candidate
    torch.manual_seed(args.seed)
    base_files = base_snapshot(args.base)
    data_files = data_snapshot(args.manifest, rows)
    parent_files = None
    history = snapshot(rows, args.manifest.resolve().parent)
    if args.parent:
        parent_meta = verify_candidate(args.parent, base_files)
        require_corrected_history(parent_meta.get("replay_snapshot"), history, args.manifest.resolve().parent)
        if args.steps < len(rows["train"]):
            raise ValueError("续训必须至少覆盖全部历史和新增训练样本一轮。")
        parent_files = adapter_snapshot(args.parent)
    identity = dict(kind="qwen3-vl", base=base_files, data=data_files, parent=parent_files,
                    steps=args.steps, seed=args.seed, max_tokens=args.max_tokens, recipe=2, accumulation=args.accumulation,
                    quantization=getattr(plan,"quantization",None))
    checkpoint = Checkpoint(checkpoint_path(args.output), identity, updates(args.steps,args.accumulation))
    model, processor, device = runtime(args.base, args.parent, True, plan=plan)
    batches = [lambda row=row: assistant_batch(processor, row, args.max_tokens) for row in rows["train"]]
    from .vision_eval import compare, measure
    holdout = [lambda row=row: assistant_batch(processor, row, args.max_tokens) for row in rows["holdout"]]
    from .parameter_evidence import parameter_digest, require_change
    initial_parameters = parameter_digest(model)
    before = measure(model, holdout, device)
    losses = fit(model, batches, args.steps, device, args.seed, plan=plan, checkpoint=checkpoint, accumulation=args.accumulation)
    evidence = require_change(initial_parameters, parameter_digest(model))
    validation = compare(before, measure(model, holdout, device))
    if (base_files != base_snapshot(args.base) or data_files != data_snapshot(args.manifest, rows)
            or (args.parent and parent_files != adapter_snapshot(args.parent))):
        raise ValueError("训练期间基础模型、数据或父权重发生变化。")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete candidate. Never overwrite or auto-activate.
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".vision-stage-") as tmp:
        stage = Path(tmp) / "candidate"
        model.save_pretrained(str(stage), safe_serialization=True)
        meta = {"status": "candidate_unverified", "kind": "qwen3-vl-lora", "base": str(args.base.resolve()),
                "parent": str(args.parent.resolve()) if args.parent else None,
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "steps": args.steps, "seed": args.seed, "max_tokens": args.max_tokens, "losses": losses,
                "train": len(rows["train"]), "holdout": len(rows["holdout"])}
        meta["validation"] = validation
        meta["parameter_evidence"] = evidence
        meta["replay_snapshot"] = history
        meta["checkpoint_identity"] = checkpoint.identity
        meta["training_policy"] = plan.status()
        meta.update(base_snapshot=base_files, data_snapshot=data_files, parent_snapshot=parent_files,
                    adapter_snapshot=adapter_snapshot(stage))
        meta["weights_sha256"] = meta["adapter_snapshot"]["adapter_model.safetensors"]
        (stage / "training.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if args.output.exists():
            raise ValueError("禁止覆盖已有权重目录。")
        stage.rename(args.output)
        checkpoint.path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int)
    budget.add_argument("--epochs", type=int, help="完整数据轮次，默认 1")
    p.add_argument("--nf4",action="store_true",help="实验性 CUDA NF4 QLoRA；先验证内核与资源")
    p.add_argument("--accumulation", type=int, choices=range(1,65), default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=4096)
    a = p.parse_args()
    if (a.output.exists() or (a.steps is not None and a.steps < 1)
            or (a.epochs is not None and not 1 <= a.epochs <= 100) or a.max_tokens < 256):
        p.error("输出必须为新目录，训练步数及上下文预算必须有效。")
    rows = load_dataset(a.manifest)
    if a.steps is None:
        a.steps = len(rows['train']) * (a.epochs or 1)
    train(a, rows)


if __name__ == "__main__":
    main()
