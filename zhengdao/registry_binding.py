"""Bind candidate identity and keep experimental feedback separate from model selection."""
from pathlib import Path


def require_training_weight(meta, weight):
    if meta.get('adapter_sha256') != weight:
        raise ValueError('Candidate weight differs from training metadata')


def resolve_generation(registry_root, models, experimental_vision=False):
    from .model_registry import Registry
    root = Path(registry_root)
    adapter = Registry(root/'generation_registry.json', Path(models)/'sdxl').current()
    feedback = root/'experimental-vision' if experimental_vision else root
    return adapter, feedback
