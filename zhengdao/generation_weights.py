"""Verify the serialized Diffusers UNet adapter against the live converted tensors."""


def verify_saved(path, expected):
    import torch
    from safetensors.torch import load_file
    actual = load_file(str(path), device='cpu')
    if not expected or actual.keys() != {'unet.'+k for k in expected}:
        raise ValueError('Serialized UNet adapter keys differ')
    for k, value in expected.items():
        saved = actual['unet.'+k]
        ref = value.detach().cpu()
        if saved.dtype != ref.dtype or not torch.isfinite(saved).all() or not torch.equal(saved, ref):
            raise ValueError('Serialized UNet adapter differs: '+k)
    return dict(tensors=len(actual), elements=sum(x.numel() for x in actual.values()), exact_match=True)
