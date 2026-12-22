"""Pin local supervision weights before launching a training job."""
from pathlib import Path
import hashlib


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def configure(req):
    if not req.get('auto_audit', False):
        return None
    if req['auto_audit'] is not True:
        raise ValueError('自动审核开关无效')
    result = {}
    for role in ('teacher', 'reviewer'):
        files = {}
        for key in ('binary', 'model', 'mmproj'):
            path = Path(req[role+'_'+key]).expanduser()
            if not path.is_absolute() or not path.is_file():
                raise ValueError('请选择本地审核引擎及权重文件')
            files[key] = str(path.resolve())
        result[role] = dict(files=files, hashes={k:digest(p) for k,p in files.items()})
    verify(result)
    return result


def verify(config):
    for role in ('teacher', 'reviewer'):
        record = config[role]
        if set(record['files']) != {'binary','model','mmproj'} or record['hashes'] != {k:digest(p) for k,p in record['files'].items()}:
            raise ValueError('自动审核模型或引擎文件已变化')
    if config['teacher']['hashes']['model'] == config['reviewer']['hashes']['model']:
        raise ValueError('教师与审核模型不得使用相同权重')


def build(config):
    if config is None:
        return None
    verify(config)
    from .local_engines import ManagedVision
    from .label_audit import local_auditor
    return local_auditor(*(ManagedVision(**config[r]['files']) for r in ('teacher','reviewer')))
