"""Stop only a worker tree owned by this application."""
import os
import signal
import subprocess


def spawn_options():
    return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}


def stop_tree(child):
    if child.poll() is not None:
        return
    if os.name == 'nt':
        result = subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                                capture_output=True, timeout=30)
        if result.returncode and child.poll() is None:
            raise RuntimeError('无法清理模型进程树，请检查系统权限')
    else:
        # Freeze each parent before discovering its children, including workers
        # that created a separate session. Never select processes by name.
        import psutil
        frozen = []
        def freeze(proc):
            try:
                proc.suspend()
                frozen.append(proc)
                for descendant in proc.children():
                    freeze(descendant)
            except psutil.NoSuchProcess:
                pass
        try:
            freeze(psutil.Process(child.pid))
            for proc in reversed(frozen):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
        finally:
            # Do not leave suspended workers if enumeration or termination fails.
            for proc in reversed(frozen):
                try:
                    proc.resume()
                except psutil.NoSuchProcess:
                    pass
    child.wait(timeout=30)
