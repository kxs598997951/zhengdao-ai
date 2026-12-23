"""Resolve the torchvision wheel without changing an existing torch build."""
from packaging.version import Version


def wheel_for(torch_version, kind, system, cuda_version=None):
    v=Version(torch_version)
    if v.major!=2 or v.minor<8 or v.is_prerelease or v.is_devrelease or v.post is not None:
        raise ValueError('SAM2 需要匹配的稳定版 PyTorch/torchvision 构建')
    public=f'0.{v.minor+15}.{v.micro}'
    tag=v.local
    if kind=='cuda':
        if not tag:
            if not cuda_version or not cuda_version.replace('.','').isdigit():
                raise ValueError('无法确认现有 PyTorch CUDA 版本，不修改现有环境')
            tag='cu'+cuda_version.replace('.','')
        if not tag.startswith('cu') or not tag[2:].isdigit():
            raise ValueError('现有 PyTorch 并非可匹配的 CUDA 构建')
    elif system=='Darwin':
        tag=None
    elif tag not in (None,'cpu'):
        raise ValueError('现有 PyTorch 构建与 CPU 环境不一致')
    if kind=='cpu' and system!='Darwin':
        tag='cpu'
    if tag:
        return 'torchvision=='+public+'+'+tag,'https://download.pytorch.org/whl/'+tag
    return 'torchvision=='+public,'https://pypi.org/simple'
