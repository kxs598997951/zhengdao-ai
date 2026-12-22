"""Detect local model file replacement or mutation during corpus generation."""
from pathlib import Path


def signature(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return (str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


class ModelGuard:
    def __init__(self, worker):
        self.worker = worker
        self.initial = self.current()

    def current(self):
        return tuple(signature(p) for p in (self.worker.model, self.worker.mmproj))

    def check(self):
        if self.current() != self.initial:
            raise RuntimeError('教师权重文件发生变化，禁止发布本次监督快照。')
