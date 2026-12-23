"""Retry only confirmed resource failures, with a fresh worker per attempt."""


class StageError(ValueError):
    def __init__(self, message, resource=False, code=None):
        super().__init__(message)
        self.resource = resource
        self.code = code


def resource_failure(exc):
    if isinstance(exc, StageError):
        return exc.resource
    if isinstance(exc, MemoryError) or type(exc).__name__ == 'OutOfMemoryError':
        return True
    if not isinstance(exc, RuntimeError):
        return False
    return any(s in str(exc).lower() for s in (
        'out of memory', 'cannot allocate memory', 'not enough memory',
        "can't allocate memory", 'defaultcpuallocator'))


def retry_stage(run, modes=('full', 'offload', 'disk', 'compact', 'disk_compact')):
    failures = []
    for mode in modes:
        try:
            return run(mode)
        except StageError as exc:
            if not exc.resource:
                raise
            failures.append(f'{mode}: {exc}')
    raise StageError('SDXL 资源不足：' + '; '.join(failures), resource=True)
