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
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait(timeout=30)
