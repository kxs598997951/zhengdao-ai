"""Inspect an existing Python without installing anything or importing AI packages.

Compatible CPython versions are constrained by the application's current binary
dependency set (not just whether the interpreter is newer).
"""
import argparse
import platform
import struct
import sys
import sysconfig


def compatibility(implementation, version, bits, machine, free_threaded=False, releaselevel="final"):
    if implementation != "CPython":
        return "requires CPython"
    if tuple(version[:2]) not in ((3, 12), (3, 13)):
        return "current AI dependencies require CPython 3.12 or 3.13 (PyTorch 2.8 wheels do not support Python 3.15)"
    if bits != 64 or machine.lower() not in ("amd64", "x86_64", "arm64", "aarch64"):
        return "requires a supported native 64-bit interpreter"
    if free_threaded or releaselevel != "final":
        return "requires a standard stable CPython build"
    return None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--venv",action="store_true")
    args=p.parse_args()
    machine=platform.machine()
    error=compatibility(platform.python_implementation(),sys.version_info,
                        struct.calcsize("P")*8,machine,
                        bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
                        sys.version_info.releaselevel)
    if not error and platform.system()=="Windows" and machine.lower() not in ("amd64","x86_64"):
        error="requires Windows x64 Python"
    if not error and platform.system()=="Darwin" and machine.lower()!="arm64":
        error="requires native Apple Silicon Python"
    if not error and args.venv and sys.prefix==sys.base_prefix:
        error="not a project virtual environment"
    if not error and not args.venv:
        try:
            import venv
            import ensurepip
        except ImportError as exc:
            error=f"missing local venv/ensurepip support: {exc}"
    print(f"Detected Python {platform.python_version()} ({machine}, {sys.executable}): "
          + (f"not reusable: {error}" if error else "compatible, reuse locally"),flush=True)
    return int(bool(error))


if __name__=="__main__":
    sys.exit(main())
