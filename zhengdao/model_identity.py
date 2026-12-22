"""Content identity for local vision weights, independent of file names."""
import hashlib
from pathlib import Path


def file_digest(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        before = path.stat()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('模型文件在校验期间发生变化。')
    return h.hexdigest()


def vision_identity(worker):
    model = file_digest(worker.model)
    projection = file_digest(worker.mmproj)
    return {'model_sha256': model, 'projection_sha256': projection,
            'id': hashlib.sha256(bytes.fromhex(model) + bytes.fromhex(projection)).hexdigest()}


def require_distinct(teacher, reviewer):
    if teacher['model_sha256'] == reviewer['model_sha256']:
        raise ValueError('教师与审核者使用相同主模型权重。')
