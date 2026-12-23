#!/usr/bin/env python3
"""Single startup coordinator: environment, assets, verified local editor."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
from zhengdao import __version__
from download_progress import ConsoleProgress, Progress, PYPI, PYPI_MIRROR, mirrors_enabled, package_env, PreparationIncomplete

PY=sys.executable
TOOLS=ROOT/".bootstrap"

def run(args, *, env=None):
    print("+",subprocess.list2cmdline([str(a) for a in args]),flush=True)
    with subprocess.Popen([str(a) for a in args],cwd=ROOT,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                          bufsize=1) as process:
        progress=None
        label="Python 软件包"
        for line in process.stdout:
            if line.lstrip().startswith("Downloading "):
                label=line.strip().split(" ",1)[1]
                progress=None
            match=re.fullmatch(r"Progress (\d+) of (\d+)\s*",line)
            if match:
                current,total=map(int,match.groups())
                if progress is None or current<progress.offset or total!=progress.total:
                    progress=Progress(label,total,current)
                progress.emit(current)
            else:
                print(line,end="",flush=True)
        code=process.wait()
    if code:
        raise subprocess.CalledProcessError(code,args)

def configure_storage():
    from zhengdao.storage import configure_cache
    configure_cache(ROOT, tools=TOOLS)
    print(f"项目下载缓存及临时安装目录：{TOOLS}（不再使用默认 C 盘缓存）",flush=True)
    print(f"项目盘可用空间：{shutil.disk_usage(ROOT).free/1024**3:.1f} GiB",flush=True)

def pip_progress_mode():
    # Older pip versions don't have raw progress. Check the local CLI, not the network.
    try:
        result=subprocess.run([PY,"-m","pip","install","--help"],cwd=ROOT,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",timeout=15)
        section=result.stdout.partition("--progress-bar")[2].split("\n\n",1)[0][:600]
        return "raw" if re.search(r"\braw\b",section) else "on"
    except (OSError,subprocess.SubprocessError):
        return "on"

def install_packages(cmd,requirements,indices,wheel_mirror=None):
    mode=pip_progress_mode()
    # The official PyTorch index stays separate from general PyPI. No mixed indexes.
    attempts=max(3,len(indices)*2)
    for attempt in range(attempts):
        index=indices[attempt%len(indices)]
        use_wheel_mirror=wheel_mirror is not None and index==PYPI_MIRROR
        env=package_env(direct=index==PYPI_MIRROR)
        # Force install source only for this invocation, preventing a global extra-index
        # from overriding the selected source or substituting a CPU torch build.
        env.pop("PIP_EXTRA_INDEX_URL",None)
        env.pop("PIP_NO_INDEX",None)
        env.pop("PIP_FIND_LINKS",None)
        env.pop("PIP_TRUSTED_HOST",None)
        env["PIP_CONFIG_FILE"]=os.devnull
        env["PYTHONUNBUFFERED"]="1"
        print(f"Python 依赖下载源：{index}（{attempt+1}/{attempts}）",flush=True)
        args=cmd+["--index-url",index,"--progress-bar",mode,"--timeout","30","--retries","3",
                  "--log",str(ROOT/"logs"/"pip-install.log")]
        if use_wheel_mirror:
            # Exact CUDA build on a known cloud mirror; dependencies from TUNA.
            print(f"PyTorch wheel mirror: {wheel_mirror}",flush=True)
            args+=["--find-links",wheel_mirror]
        args+=requirements
        try:
            if mode=="raw":
                run(args,env=env)
            else:
                # A real console is needed by older pip's Rich renderer.
                # Keep its own --log for diagnostics rather than buffering its progress.
                print("使用本地 pip 原生实时进度。",flush=True)
                run_native(args,env=env)
            return
        except subprocess.CalledProcessError:
            if attempt+1==attempts: raise
            import time
            print("依赖未安装完成，自动换源/重试；已安装包继续复用。",flush=True)
            time.sleep(min(2**attempt,8))

def run_native(args,env=None):
    print("+",subprocess.list2cmdline([str(a) for a in args]),flush=True)
    tty=None
    if os.name!="nt":
        try: tty=open("/dev/tty","w")
        except OSError: pass
    try:
        subprocess.run([str(a) for a in args],cwd=ROOT,env=env,check=True,
                       stdout=tty,stderr=tty)
    finally:
        if tty: tty.close()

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
    h=hashlib.sha256(f"python={sys.version_info.major}.{sys.version_info.minor};torch>=2.8,<3;backend={kind}".encode())
    for path in sorted(ROOT.glob("requirements*.txt")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()

IMPORTS="import PIL, numpy, cv2, onnxruntime, torch, transformers, diffusers, accelerate, peft, psutil, huggingface_hub, safetensors; from transformers import Qwen3VLForConditionalGeneration, Sam2Model, Sam2Processor; from diffusers import StableDiffusionXLInpaintPipeline"
PROBES={
    "cuda":"import torch; assert torch.version.cuda is not None and torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name()); print(torch.ones(1,device='cuda').sum().item()); torch.cuda.synchronize()",
    "mps":"import torch; assert torch.backends.mps.is_available(), 'Metal unavailable'; print(torch.ones(1,device='mps').sum().item())",
    "cpu":"import torch; print(torch.ones(1).sum().item())",
}

def dependency_problems():
    from dependency_check import read_requirements,problems
    return problems(read_requirements(ROOT/"requirements-quality.txt"))

def torch_compatible():
    from dependency_check import Requirement,problems
    # A missing transitive package is handled by regular dependency repair;
    # the torch distribution itself need not be downloaded again.
    try:
        return Requirement("torch>=2.8,<3").specifier.contains(metadata.version("torch"),prereleases=False)
    except metadata.PackageNotFoundError:
        return False

def torch_cuda_build():
    # A CPU wheel must not be used for an NVIDIA setup. If import fails but
    # metadata proves this is a CUDA wheel, repair dependencies without replacing it.
    try:
        version=metadata.version("torch")
    except metadata.PackageNotFoundError:
        return False
    return check([PY,"-c","import torch; assert torch.version.cuda is not None"]) or "+cu" in version

def record_dependencies(kind):
    stamp=TOOLS/"dependencies.json"
    tmp=stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fingerprint":signature(kind),"backend":kind,
                              "python":sys.version.split()[0]}),encoding="utf-8")
    tmp.replace(stamp)

def prepare_sam2_runtime(kind,offline=False):
    probe="import torch, torchvision; assert torchvision.extension._has_ops(); print(torchvision.__version__)"
    if kind=="cuda":
        probe+="; assert torchvision.extension._check_cuda_version()!=-1"
    if check([PY,"-c",probe]):
        print("复用已兼容 torchvision 运行时。",flush=True)
        return
    if offline:
        raise RuntimeError("离线模式缺少兼容的 torchvision；请联网补齐一次。")
    if sys.prefix==sys.base_prefix:
        raise RuntimeError("请使用项目虚拟环境安装 torchvision。")
    from zhengdao.sam_dependencies import wheel_for
    version=metadata.version("torch")
    cuda_version=None
    if kind=="cuda" and "+" not in version:
        cuda_version=subprocess.check_output([PY,"-c","import torch; print(torch.version.cuda)"],
                                            text=True,encoding="utf-8",timeout=30).strip()
    requirement,index=wheel_for(version,kind,platform.system(),cuda_version)
    indices=[index]
    mirror=None
    if mirrors_enabled() and index.endswith("/cu128"):
        indices=[PYPI_MIRROR,index]
        mirror="https://mirrors.aliyun.com/pytorch-wheels/cu128/"
    elif mirrors_enabled() and index==PYPI:
        indices=[PYPI_MIRROR,PYPI]
    # Install only the matching torchvision wheel. Never replace working torch.
    cmd=[PY,"-m","pip","install","--disable-pip-version-check","--only-binary=:all:","--no-deps","--force-reinstall"]
    install_packages(cmd,[requirement],indices,wheel_mirror=mirror)
    run([PY,"-c",probe])


def install_dependencies(kind,offline=False):
    # The previous stamp is only a record. Actual versions and runtime tests
    # are authoritative, even on the first startup or after a software update.
    problems=dependency_problems()
    torch_ok=torch_compatible() and (kind!="cuda" or torch_cuda_build())
    print(f"本地依赖检查：{len(problems)} 项缺失或版本不符；PyTorch 构建："
          + ("兼容" if torch_ok else "需要补齐或更换"),flush=True)
    for problem in problems:
        print("  -",problem,flush=True)
    if not torch_ok or problems:
        if offline:
            raise RuntimeError("离线检查未通过；仅缺失或不兼容的依赖需要安装。")
        if sys.prefix==sys.base_prefix:
            raise RuntimeError("请通过统一启动入口创建项目虚拟环境；不修改系统 Python。")
        cmd=[PY,"-m","pip","install","--disable-pip-version-check","--only-binary=:all:"]
        if not torch_ok:
            if shutil.disk_usage(ROOT).free<10*1024**3:
                raise RuntimeError("PyTorch 缺失或不兼容，安装前至少预留 10 GiB；实际需求视构建与缓存而定。")
            if kind=="cuda":
                # Explicit vendor wheel. No force reinstall or indiscriminate upgrade.
                install_packages(cmd,["torch==2.8.0+cu128"],
                    [PYPI_MIRROR,"https://download.pytorch.org/whl/cu128"] if mirrors_enabled()
                    else ["https://download.pytorch.org/whl/cu128"],
                    wheel_mirror="https://mirrors.aliyun.com/pytorch-wheels/cu128/")
            elif kind=="cpu" and platform.system()!="Darwin":
                install_packages(cmd,["torch==2.8.0+cpu"],["https://download.pytorch.org/whl/cpu"])
            else:
                install_packages(cmd,["torch==2.8.0"],[PYPI_MIRROR,PYPI] if mirrors_enabled() else [PYPI])
        # Check again after the accelerator wheel has brought its own dependencies.
        remaining=dependency_problems()
        if remaining:
            print("仅补齐项目清单中不满足的依赖；已兼容的包由 pip 复用。",flush=True)
            install_packages(cmd,["-r","requirements-quality.txt"],[PYPI_MIRROR,PYPI] if mirrors_enabled() else [PYPI])
        remaining=dependency_problems()
        if remaining:
            raise RuntimeError("安装后仍有依赖冲突："+ "; ".join(remaining))
    else:
        print("依赖版本已满足，无需联网安装。",flush=True)
    prepare_sam2_runtime(kind,offline)
    # Versions alone are insufficient: check actual imports and accelerator kernel.
    try:
        run([PY,"-c",IMPORTS])
        run([PY,"-c",PROBES[kind]])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("已检测到依赖或硬件运行异常；请查看上方具体错误。"
                           "不会无差别重新下载整个环境；系统驱动需与当前 PyTorch 构建兼容。") from exc
    record_dependencies(kind)
    print("环境版本、导入及硬件运算检查通过。",flush=True)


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


def prepare_raw(offline, *, required=False):
    """Keep ordinary photo editing available even if RAW setup fails."""
    try:
        if importlib.util.find_spec("rawpy") is None:
            if offline or sys.prefix == sys.base_prefix:
                raise RuntimeError("请联网使用项目启动器补齐 RAW 解码组件。")
            print("正在为 CR3 等原图安装 RAW 解码组件 rawpy…", flush=True)
            install_packages(
                [PY, "-m", "pip", "install", "--only-binary=:all:", "--disable-pip-version-check", "--no-deps"],
                ["rawpy==0.25.1"], [PYPI_MIRROR, PYPI] if mirrors_enabled() else [PYPI])
        run([PY, "-c", "import rawpy; print('RAW ready:', rawpy.__version__)"])
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if required:
            raise
        print(f"RAW 暂不可用，仍可打开普通照片。请查看 logs/bootstrap.log。原因：{exc}", flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description="正道的光 AI 统一准备及启动")
    parser.add_argument("--offline",action="store_true",help="仅验证本地资源，不联网")
    parser.add_argument("--prepare-only",action="store_true",help="准备环境和资产后退出（诊断/测试）")
    parser.add_argument("--training-assets",action="store_true",help="额外下载 4B 原始视觉训练权重（约 8.89 GB，非编辑必需）")
    parser.add_argument("--raw-support",action="store_true",help="要求 RAW 解码组件检查成功，否则停止启动")
    parser.add_argument("--desktop",action="store_true",help="启动原生客户端（默认）")
    parser.add_argument("--models",type=Path,help="模型目录（默认项目 models）")
    parser.add_argument("--personal-dir",type=Path,help="学习数据目录（默认自动解析）")
    args,serve_args=parser.parse_known_args(argv)
    from zhengdao.storage import resolve_layout
    try:
        models,data = resolve_layout(ROOT,models=args.models,personal=args.personal_dir)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    print(f"正道的光 AI V{__version__}",flush=True)
    TOOLS.mkdir(exist_ok=True)
    (ROOT/"logs").mkdir(exist_ok=True)
    configure_storage()
    models.mkdir(parents=True,exist_ok=True)
    # Prevent concurrent writers during model/dependency preparation.
    with startup_lock(TOOLS/"startup.lock"):
        kind=backend()
        print("自动检测运行后端：",kind,flush=True)
        install_dependencies(kind,args.offline)
        prepare_raw(args.offline, required=args.raw_support)
        if kind=="cpu":
            print("未发现可用 CUDA / Metal；基础功能和 CPU 候选训练可用性取决于内存，高质量推理当前仍需 CUDA/MPS。",flush=True)
        from zhengdao.deployment import choose
        raw = subprocess.check_output([PY, "-c", "import json; from zhengdao.hardware import probe; print(json.dumps(probe().status()))"], cwd=ROOT, text=True, encoding="utf-8")
        profile = choose(json.loads(raw.strip().splitlines()[-1]))
        print("下载前资源评估（尚未实测推理）：",json.dumps(profile,ensure_ascii=False),flush=True)
        if args.training_assets:
            print("已明确请求原始 4B 训练资产；下载校验不代表训练可运行。",flush=True)
        assets_module().prepare(models,quality=profile["sdxl"],training=args.training_assets,offline=args.offline,profile=profile)
    if args.prepare_only:
        return
    run([PY,"-c","import tkinter; from PIL import ImageTk; print('Tk native client:', tkinter.TkVersion)"])
    env=os.environ.copy()
    env.update(HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    run([PY,"-m","zhengdao.desktop","--models",str(models),"--personal-dir",str(data),*serve_args],env=env)

class Tee:
    def __init__(self,stream,log):
        self.stream,self.log=stream,log
        self.console_progress=ConsoleProgress(stream)
    def write_progress(self,label,state,rate,eta,done=False):
        self.console_progress.update(label,state,rate,eta,done)
        self.log.write(f"  {label} {state} | {rate} | ETA {eta}\n")
        self.log.flush()
    def write(self,text):
        if text:
            self.console_progress.finish()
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
            print("\n已停止，已下载文件与断点保留。重新启动继续。",flush=True)
            sys.exit(130)
        except PreparationIncomplete as exc:
            print(f"\n资源准备未完成：{exc}",flush=True)
            sys.exit(1)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        finally:
            sys.stdout.console_progress.finish()
            sys.stdout,sys.stderr=out,err
