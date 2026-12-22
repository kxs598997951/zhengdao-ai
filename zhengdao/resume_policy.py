"""Do not switch numerical training recipes underneath saved optimizer state."""
import json
from .checkpoint import checkpoint_path


def saved_quantization(output):
    path = checkpoint_path(output)
    if not path.exists():
        return False, None
    from safetensors import safe_open
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = json.loads(f.metadata()['checkpoint'])
    policy = meta.get('policy')
    if meta.get('schema') != 1 or not isinstance(policy, dict):
        raise ValueError('无法识别训练检查点策略，保留原检查点')
    mode = policy.get('quantization')
    if mode not in (None, 'nf4'):
        raise ValueError('未知检查点量化策略')
    return True, mode


def require_compatible(output, mode):
    exists, saved = saved_quantization(output)
    if exists and saved != mode:
        raise ValueError('检查点量化策略不兼容；保留原检查点，不自动覆盖或切换')


def select_quantized(output, select):
    require_compatible(output, 'nf4')
    return select()
