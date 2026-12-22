"""Validate SDXL conditioning before writing the bounded-memory cache."""


def condition(pipe, pair, device):
    import torch
    from torch.nn.functional import adaptive_max_pool2d
    prompt, target, visible, matte = pair
    if (target.ndim != 4 or target.shape[:2] != (1, 3)
            or visible.shape != target.shape or matte.shape != (1, 1, *target.shape[2:])
            or not torch.all((matte == 0) | (matte == 1)) or not matte.any()
            or not torch.equal(visible, target * (1-matte))):
        raise ValueError('Invalid aligned conditioning inputs')
    with torch.no_grad():
        encoded, _, pooled, _ = pipe.encode_prompt(prompt=prompt, device=device, do_classifier_free_guidance=False)
        def latent(image):
            sample = pipe.vae.encode(image.to(device)).latent_dist.sample()
            return (sample * pipe.vae.config.scaling_factor).cpu()
        target_latent, context = latent(target), latent(visible)
    if target_latent.ndim != 4 or target_latent.shape[:2] != (1, 4) or context.shape != target_latent.shape:
        raise ValueError('Invalid VAE latent shape')
    mask = adaptive_max_pool2d(matte, target_latent.shape[-2:])
    h, w = target.shape[-2:]
    sample = (target_latent, context, mask, encoded.cpu(), pooled.cpu(), torch.tensor([[h, w, 0, 0, h, w]]))
    if not all(torch.isfinite(x).all() for x in sample):
        raise ValueError('Nonfinite conditioning tensor')
    return sample
