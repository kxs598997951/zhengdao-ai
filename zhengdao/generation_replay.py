"""Bind generation continuation to parent weights and historical pairs."""
import json
from pathlib import Path
from .checkpoint import fingerprint, pair_snapshot

WEIGHT = 'pytorch_lora_weights.safetensors'


def snapshot(train, holdout):
    def ids(folders):
        return sorted({json.dumps(row, sort_keys=True) for row in pair_snapshot(folders)})
    result = dict(train=ids(train), holdout=ids(holdout))
    if not all(result.values()) or set(result['train']) & set(result['holdout']):
        raise ValueError('需要独立且非空的生成训练与留出集')
    if {json.loads(x)['source.png'] for x in result['train']} & {json.loads(x)['source.png'] for x in result['holdout']}:
        raise ValueError('训练与留出原图重复')
    return result


def parent_snapshot(parent, base, history):
    from .replay import require_history
    parent = Path(parent)
    meta = json.loads((parent/'training.json').read_text(encoding='utf-8'))
    weight = fingerprint(parent/WEIGHT)
    if meta.get('base_snapshot') != base or meta.get('adapter_sha256') != weight:
        raise ValueError('父生成权重或基础模型指纹不一致')
    require_history(meta.get('replay_snapshot'), history)
    return dict(weight=weight, metadata=fingerprint(parent/'training.json'))


def restore_adapter(unet, parent):
    from safetensors.torch import load_file
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    raw = load_file(str(Path(parent)/WEIGHT), device='cpu')
    if not raw or any(not k.startswith('unet.') for k in raw):
        raise ValueError('父适配器必须仅包含 UNet 权重')
    weights = convert_unet_state_dict_to_peft({k[5:]: v for k,v in raw.items()})
    expected = get_peft_model_state_dict(unet)
    if weights.keys() != expected.keys() or any(weights[k].shape != expected[k].shape for k in expected):
        raise ValueError('父适配器结构不匹配')
    set_peft_model_state_dict(unet, weights)
    import torch
    loaded = get_peft_model_state_dict(unet)
    if any(not torch.equal(loaded[k].detach().cpu(), weights[k].to(dtype=loaded[k].dtype)) for k in weights):
        raise ValueError('父适配器加载校验失败')
