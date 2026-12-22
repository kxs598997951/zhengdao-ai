"""Check serialized LoRA tensors against the live adapter, without loading a second base."""
from pathlib import Path


def verify_weights(folder, expected):
    import torch
    from safetensors.torch import load_file
    actual = load_file(str(Path(folder)/'adapter_model.safetensors'), device='cpu')
    if not expected or actual.keys() != expected.keys():
        raise ValueError('LoRA权重键不一致')
    elements = 0
    for key, value in expected.items():
        reference = value.detach().cpu()
        saved = actual[key]
        if (saved.shape != reference.shape or saved.dtype != reference.dtype
                or not torch.isfinite(saved).all() or not torch.equal(saved, reference)):
            raise ValueError('LoRA权重张量不一致：'+key)
        elements += saved.numel()
    return dict(tensors=len(actual), elements=elements, exact_match=True)


def verify_live_adapter(folder, model):
    from peft import get_peft_model_state_dict
    return verify_weights(folder, get_peft_model_state_dict(model))
