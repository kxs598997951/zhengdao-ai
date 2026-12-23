"""Thread-local cooperative cancellation for a single desktop edit."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Thread
from .process_tree import stop_tree

_current = ContextVar('edit_cancel', default=None)


class Cancelled(RuntimeError):
    pass


def check():
    event = _current.get()
    if event is not None and event.is_set():
        raise Cancelled('用户已取消修图任务')


@contextmanager
def scope(event):
    token = _current.set(event)
    try:
        check()
        yield
        check()
    finally:
        _current.reset(token)


@contextmanager
def watch(child):
    event = _current.get()
    if event is None:
        yield
        return
    finished = Event()
    errors = []
    def monitor():
        while not finished.wait(.1):
            if event.is_set():
                try:
                    stop_tree(child)
                except Exception as exc:
                    errors.append(exc)
                return
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()
        if errors:
            raise RuntimeError('取消时进程清理失败') from errors[0]
        check()
