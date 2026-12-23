"""Pinned public SAM2.1 tiny assets, verified before reuse."""
import hashlib
import json
from pathlib import Path

REPO='facebook/sam2.1-hiera-tiny'
REV='9866765cbd4d2d65d5be8b7af03a4c761eeb592b'
GROUP='sam2.1-tiny'
WEIGHT='model.safetensors'
WEIGHT_SIZE=155908064
WEIGHT_SHA='48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7'
CONFIGS=('config.json','preprocessor_config.json','processor_config.json','video_preprocessor_config.json')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verified(root):
    root=Path(root)
    try:
        stamp=json.loads((root/'.verified-configs.json').read_text(encoding='utf-8'))
        return (stamp['revision']==REV and set(stamp['files'])==set(CONFIGS)
                and (root/WEIGHT).stat().st_size==WEIGHT_SIZE and digest(root/WEIGHT)==WEIGHT_SHA
                and all(digest(root/name)==stamp['files'][name] for name in CONFIGS))
    except (OSError,ValueError,KeyError,TypeError):
        return False


def prepare_configs(root, offline=False):
    root=Path(root)
    if verified(root):
        return
    if offline:
        raise ValueError('SAM2 配置或权重未通过本地完整性校验')
    from huggingface_hub import hf_hub_download
    from huggingface_hub import hf_hub_url, get_hf_file_metadata
    root.mkdir(parents=True,exist_ok=True)
    hashes={}
    # Obtain immutable revision metadata from official host and verify Git blob IDs.
    for name in CONFIGS:
        url=hf_hub_url(REPO,name,revision=REV)
        meta=get_hf_file_metadata(url,token=False,timeout=25)
        if meta.commit_hash!=REV or not meta.size or meta.size>65536 or not meta.etag or len(meta.etag)!=40:
            raise ValueError('SAM2 固定配置元数据无效：'+name)
        path=Path(hf_hub_download(REPO,name,revision=REV,local_dir=root,token=False,force_download=True,etag_timeout=25))
        data=path.read_bytes()
        if len(data)!=meta.size or hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=meta.etag:
            raise ValueError('SAM2 配置摘要不匹配：'+name)
        if not isinstance(json.loads(data),dict):
            raise ValueError('SAM2 配置格式无效：'+name)
        hashes[name]=hashlib.sha256(data).hexdigest()
    temp=root/'.verified-configs.tmp'
    temp.write_text(json.dumps({'revision':REV,'files':hashes}),encoding='utf-8')
    temp.replace(root/'.verified-configs.json')
    if not verified(root):
        raise ValueError('SAM2 权重或配置校验失败')
