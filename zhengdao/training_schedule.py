"""Bounded-memory, full-coverage training schedule and temporary latent cache."""
import random
from pathlib import Path


FIELDS = ('target', 'visible', 'mask', 'embedding', 'pooled', 'times')


def epoch_indices(count, steps, seed=42):
    if count < 1 or steps < 1:
        raise ValueError('训练样本数及步数必须大于零。')
    rng = random.Random(seed)
    remaining = steps
    while remaining:
        order = list(range(count))
        rng.shuffle(order)
        for index in order[:remaining]:
            yield index
        remaining -= min(count, remaining)


def training_budget(count, steps=None, epochs=None):
    if count < 1:
        raise ValueError('没有训练样本。')
    if epochs is not None:
        if steps is not None or not 1 <= epochs <= 100:
            raise ValueError('轮次范围为 1–100，不能同时指定步数。')
        return count, count*epochs
    steps = 60 if steps is None else steps
    if not 1 <= steps <= 500:
        raise ValueError('步数范围为 1–500；完整素材训练请使用 --epochs。')
    return min(count,steps), steps


class LatentCache:
    """One Safetensors file per sample; only the current batch is read into RAM."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.count = 0

    def append(self, sample):
        from safetensors.torch import save_file
        if len(sample) != len(FIELDS):
            raise ValueError('潜变量字段不完整。')
        data = {k: v.detach().cpu().contiguous().clone() for k,v in zip(FIELDS,sample)}
        path = self.root/f'{self.count:08d}.safetensors'
        save_file(data, str(path))
        self.count += 1

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        from safetensors.torch import load_file
        if not 0 <= index < self.count:
            raise IndexError(index)
        data = load_file(str(self.root/f'{index:08d}.safetensors'),device='cpu')
        if data.keys() != set(FIELDS):
            raise ValueError('潜变量缓存字段损坏。')
        return tuple(data[k] for k in FIELDS)
