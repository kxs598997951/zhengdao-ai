#!/usr/bin/env python3
"""Single startup coordinator: environment, assets, verified local editor."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from zhengdao import __version__

PY=sys.executable
TOOLS=ROOT/".bootstrap"

def run(args, *, env=None):
    print("+",subprocess.list2cmdline([str(a) for a in args]),flush=True)
    with subprocess.Popen([str(a) for a in args],cwd=ROOT,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                          bufsize=1) as process:
        for line in process.stdout:
            print(line,end="",flush=True)
        code=process.wait()
    if code:
        raise subprocess.CalledProcessError(code,args)

def check(args):
    return subprocess.run([str(a) for a in args],cwd=ROOT,stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode==0

def nvidia_present():
    candidates=[shutil.which("nvidia-smi")]
    if os.name=="nt":
        candidates.append(str(Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32"/"nvidia-smi.exe"))
        candidates.append(str(Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"NVIDIA Corporation"/"NVSMI"/"nvidia-smi.exe"))
    for command in candidates:
        if command and Path(command).is_file() and check([command,"-L"]):
            return True
    return False

def backend():
    if nvidia_present():
        return "cuda"
    if platform.system()=="Darwin" and platform.machine()=="arm64":
        return "mps"
    return "cpu"

def signature(kind):
    h=hashlib.sha256(f"python=3.12;torch=2.8.0;backend={kind}".encode())
    for path in sorted(ROOT.glob("requirements*.txt")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()

IMPORTS="import PIL, numpy, cv2, onnxruntime, torch, transformers, diffusers, accelerate, peft, psutil, huggingface_hub, safetensors; from transformers import Qwen3VLForConditionalGeneration; from diffusers import StableDiffusionXLInpaintPipeline"
PROBES={
    "cuda":"import torch; assert torch.version.cuda is not None and torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name()); print(torch.ones(1,device='cuda').sum().item()); torch.cuda.synchronize()",
    "mps":"import torch; assert torch.backends.mps.is_available(), 'Metal unavailable'; print(torch.ones(1,device='mps').sum().item())",
    "cpu":"import torch; print(torch.ones(1).sum().item())",
}

def install_dependencies(kind,offline=False):
    stamp=TOOLS/"dependencies.json"
    fingerprint=signature(kind)
    try:
        cached=json.loads(stamp.read_text())
    except (OSError,ValueError):
        cached={}
    healthy=(cached.get("fingerprint")==fingerprint
             and check([PY,"-c",IMPORTS]) and check([PY,"-m","pip","check"])
             and check([PY,"-c",PROBES[kind]]))
    if healthy:
        print("环境检查通过，复用已安装依赖。",flush=True)
        return
    if offline:
        raise RuntimeError("本机依赖尚未准备或硬件检测失败；首次启动需要联网。")
    # A single known PyTorch version; install accelerator wheel from the vendor first.
    cmd=[PY,"-m","pip","install","--disable-pip-version-check"]
    if kind=="cuda":
        run(cmd+["--index-url","https://download.pytorch.org/whl/cu128","torch==2.8.0+cu128"])
    elif kind=="cpu" and platform.system()!="Darwin":
        run(cmd+["--index-url","https://download.pytorch.org/whl/cpu","torch==2.8.0+cpu"])
    else:
        run(cmd+["torch==2.8.0"])
    run(cmd+["-r","requirements-quality.txt"])
    run([PY,"-m","pip","check"])
    run([PY,"-c",IMPORTS])
    # A real kernel check, not just a driver/version string.
    try:
        run([PY,"-c",PROBES[kind]])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("硬件运行检测失败。请查看日志；NVIDIA 显卡需要兼容 CUDA 12.8 的驱动，不能自动替换系统驱动。") from exc
    tmp=stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fingerprint":fingerprint,"backend":kind}),encoding="utf-8")
    tmp.replace(stamp)

def assets_module():
    spec=importlib.util.spec_from_file_location("prepare_full",ROOT/"scripts"/"prepare-full.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@contextmanager
def startup_lock(path):
    """OS advisory lock automatically releases even after an interrupted process."""
    with path.open("a+b") as handle:
        if path.stat().st_size==0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("另一个启动进程正在准备环境或模型，请等待。") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=="nt":
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def main(argv=None):
    parser=argparse.ArgumentParser(description="正道的光 AI 统一准备及启动")
    parser.add_argument("--offline",action="store_true",help="仅验证本地资源，不联网")
    parser.add_argument("--prepare-only",action="store_true",help="准备环境和资产后退出（诊断/测试）")
    args,serve_args=parser.parse_known_args(argv)
    print(f"正道的光 AI V{__version__}",flush=True)
    TOOLS.mkdir(exist_ok=True)
    models=ROOT/"models"
    models.mkdir(exist_ok=True)
    # Prevent concurrent writers during model/dependency preparation.
    with startup_lock(TOOLS/"startup.lock"):
        if not (TOOLS/"dependencies.json").exists() and not args.offline:
            # Initial rough bound; exact remaining model disk check follows installation.
            if shutil.disk_usage(ROOT).free<10*1024**3:
                raise RuntimeError("环境安装至少预留 10 GiB 空间；完整下载建议有 50 GiB 以上。")
        kind=backend()
        print("自动检测运行后端：",kind,flush=True)
        install_dependencies(kind,args.offline)
        if kind=="cpu":
            print("未发现可用 CUDA / Metal；基础功能和 CPU 候选训练可用性取决于内存，高质量推理当前仍需 CUDA/MPS。",flush=True)
        assets_module().prepare(models,quality=True,training=True,offline=args.offline)
    if args.prepare_only:
        return
    env=os.environ.copy()
    env.update(HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    run([PY,"-m","zhengdao.app","serve","--open",*serve_args],env=env)

class Tee:
    def __init__(self,stream,log):
        self.stream,self.log=stream,log
    def write(self,text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)
    def flush(self):
        self.stream.flush()
        self.log.flush()

if __name__=="__main__":
    (ROOT/"logs").mkdir(exist_ok=True)
    with (ROOT/"logs"/"bootstrap.log").open("a",encoding="utf-8") as log:
        out,err=sys.stdout,sys.stderr
        sys.stdout,sys.stderr=Tee(out,log),Tee(err,log)
        try:
            main()
        except KeyboardInterrupt:
            sys.exit(130)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        finally:
            sys.stdout,sys.stderr=out,err
