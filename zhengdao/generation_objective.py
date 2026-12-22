"""SDXL inpainting epsilon objective, independent of the model loader."""
def inpaint_loss(unet, scheduler, sample, noise, timestep):
    import torch
    target, visible, mask, embedding, pooled, times = sample
    if target.ndim != 4 or target.shape[1] != 4 or visible.shape != target.shape or noise.shape != target.shape:
        raise ValueError('Invalid SDXL latent shape')
    if mask.shape != (target.shape[0], 1, *target.shape[2:]) or not torch.all((mask == 0) | (mask == 1)) or not mask.any():
        raise ValueError('Invalid inpainting latent mask')
    noisy = scheduler.add_noise(target, noise, timestep)
    prediction = unet(torch.cat([noisy, mask, visible], dim=1), timestep,
                      encoder_hidden_states=embedding,
                      added_cond_kwargs={'text_embeds': pooled, 'time_ids': times}).sample
    if prediction.shape != noise.shape:
        raise ValueError('Invalid epsilon prediction shape')
    loss = (((prediction.float()-noise.float())**2)*mask.float()).sum()/(mask.float().sum()*noise.shape[1])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite inpainting loss')
    return loss
