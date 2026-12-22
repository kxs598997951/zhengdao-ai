"""Token-weighted visual SFT updates with bounded microbatch memory."""
from .accumulation import windows
from .checkpoint import seed_step
from .training_schedule import epoch_indices


def fit(model, batches, steps, device, seed=42, plan=None, checkpoint=None, accumulation=1):
    import torch
    from contextlib import nullcontext
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('没有可训练参数。')
    optimizer = torch.optim.AdamW(params, lr=5e-5)
    model.train()
    losses = checkpoint.restore(model, optimizer) if checkpoint else []
    changed = bool(losses)
    for i, group in enumerate(windows(epoch_indices(len(batches), steps, seed), accumulation)):
        if i < len(losses):
            continue
        optimizer.zero_grad(set_to_none=True)
        total, tokens = 0.0, 0
        for j, index in enumerate(group):
            seed_step(seed, i*accumulation+j)
            batch = {k: v.to(device) for k, v in batches[index]().items()}
            n = int((batch['labels'][:, 1:] != -100).sum().item())
            if n < 1:
                raise ValueError('没有有效助手监督 token。')
            with plan.saved_tensors() if plan else nullcontext():
                loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise ValueError('非有限训练损失，禁止保存权重。')
                (loss.float()*n).backward()
            total += loss.item()*n
            tokens += n
            del batch, loss
        for p in params:
            if p.grad is not None:
                p.grad.div_(tokens)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if norm.item() > 0:
            changed = True
        optimizer.step()
        losses.append(total/tokens)
        if checkpoint and changed:
            checkpoint.maybe_save(model, optimizer, losses, plan.status() if plan else None)
    if not changed:
        raise ValueError('未观察到有效梯度，禁止保存权重。')
    return losses
