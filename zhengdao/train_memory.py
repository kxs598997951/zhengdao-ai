"""Training adapter checks and bounded optimizer allocation."""


def verify_lora_update(weights):
    import torch
    up = [v for k, v in weights.items() if 'lora_B' in k.split('.')]
    if not up or not all(torch.isfinite(v).all().item() for v in weights.values()):
        raise ValueError('LoRA 权重缺失或包含非有限值。')
    if not any(torch.count_nonzero(v).item() for v in up):
        raise ValueError('没有检测到有效的 LoRA 更新。')


def optimizer_for(params):
    import torch
    # Avoid foreach temporary tensor lists and fused-kernel compatibility assumptions.
    return torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01, foreach=False, fused=False)
