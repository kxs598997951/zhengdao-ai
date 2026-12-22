"""Deterministic held-out denoising diagnostics, not image-quality approval."""
import math
from .generation_objective import inpaint_loss


def measure(unet, scheduler, samples, device, dtype, seed):
    import torch
    if not len(samples):
        raise ValueError('Empty generation holdout')
    previous = unet.training
    generator = torch.Generator(device='cpu').manual_seed(seed)
    rows = []
    unet.eval()
    try:
        with torch.no_grad():
            for i in range(len(samples)):
                sample = tuple(x.to(device=device, dtype=dtype) for x in samples[i])
                target = sample[0]
                noise = torch.randn(target.shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
                t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=generator).to(device)
                loss = inpaint_loss(unet, scheduler, sample, noise, t)
                rows.append(float(loss.item()))
    finally:
        unet.train(previous)
    return rows


def compare(before, after):
    if not before or len(before) != len(after) or any(not math.isfinite(x) or x < 0 for x in [*before, *after]):
        raise ValueError('Invalid paired holdout losses')
    return dict(metric='masked_epsilon_mse', samples=len(before), before=before, after=after,
                mean_before=math.fsum(before)/len(before), mean_after=math.fsum(after)/len(after),
                improved=sum(b<a for a,b in zip(before,after)), regressed=sum(b>a for a,b in zip(before,after)),
                image_review_required=True, approved_for_activation=False)
