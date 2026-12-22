"""Stream local Safetensors into Accelerate's disk weight format."""
import json
from pathlib import Path


def stream_weights(source, directory, expected, writer=None):
    from safetensors import safe_open
    if writer is None:
        from accelerate.utils import offload_weight
        writer = offload_weight
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    index = {}
    with safe_open(str(source), framework='pt', device='cpu') as f:
        if set(f.keys()) != set(expected):
            raise ValueError('UNet 权重键与模型结构不一致。')
        for key in f.keys():
            tensor = f.get_tensor(key)
            if tuple(tensor.shape) != tuple(expected[key]):
                raise ValueError(f'UNet 权重形状不一致：{key}')
            writer(tensor, key, str(directory), index=index)
            del tensor
    (directory/'index.json').write_text(json.dumps(index), encoding='utf-8')


def load_disk_unet(model_dir, directory, device):
    import torch
    from accelerate import init_empty_weights, disk_offload
    from diffusers import UNet2DConditionModel
    root = Path(model_dir)/'unet'
    config = UNet2DConditionModel.load_config(str(root), local_files_only=True)
    with init_empty_weights():
        unet = UNet2DConditionModel.from_config(config)
    unet.to(dtype=torch.float16)
    expected = {key: tuple(value.shape) for key, value in unet.state_dict().items()}
    stream_weights(root/'diffusion_pytorch_model.fp16.safetensors', directory, expected)
    disk_offload(unet, offload_dir=str(directory), execution_device=device)
    return unet.eval()
