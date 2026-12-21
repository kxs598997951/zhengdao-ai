#!/usr/bin/env python3
"""Fetch pinned assets for the unified editor. Run once; no photo is a script input."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent.parent
RELEASE="b13509"
RUNTIMES={
    ("Darwin","arm64"):("macos-arm64.tar.gz",17855456,"f74ac1ef6a936a72ed52b052b1c591a5ac4b015151e156dab7533e1f475aa8ec"),
    ("Linux","x86_64"):("ubuntu-x64.tar.gz",24787686,"b5170f3cd4481f8435517ffe7d12531a910b584d5c7c0a05ad1d267f3515d8a4"),
    ("Windows","amd64"):("win-cpu-x64.zip",27716695,"b209128b36440cee92a5867b297a65e50877106f204a5f6cc8f4e1789d7b3ef9"),
}

def check(file,size,sha):
    if not file.is_file() or file.stat().st_size!=size:
        return False
    with file.open("rb") as f:
        if len(sha)==40:
            # Git blob IDs for small files from pinned Hugging Face revisions.
            h=hashlib.sha1(f"blob {size}\0".encode())
            while chunk:=f.read(1024*1024):
                h.update(chunk)
            return h.hexdigest()==sha
        return hashlib.file_digest(f,"sha256").hexdigest()==sha


def download(dst,url,size,sha,offline=False):
    if dst.is_file() and dst.stat().st_size==size:
        print(f"检查本地文件 {dst.name}（校验完整性，不下载）",flush=True)
    if check(dst,size,sha):
        print(f"复用 {dst.name}",flush=True)
        return
    if offline:
        raise ValueError(f"本地模型缺少或校验不通过：{dst.name}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    part=dst.with_name(dst.name+".part")
    for attempt in range(3):
        try:
            offset=part.stat().st_size if part.exists() else 0
            if offset>size or (offset==size and not check(part,size,sha)):
                part.unlink()
                offset=0
            if offset<size:
                request=urllib.request.Request(url,headers={"Range":f"bytes={offset}-"} if offset else {})
                with urllib.request.urlopen(request,timeout=90) as resp:
                    if offset:
                        expected=f"bytes {offset}-"
                        if resp.status!=206:
                            # Servers ignoring Range must restart, never append full data.
                            offset=0
                        elif not resp.headers.get("Content-Range","").startswith(expected):
                            raise ValueError("服务端返回了错误的断点位置。")
                    total=offset
                    last=0.0
                    print(f"下载 {dst.name}：{offset/1024**2:.1f}/{size/1024**2:.1f} MiB",flush=True)
                    with part.open("ab" if offset else "wb") as f:
                        while chunk:=resp.read(1024*1024):
                            total+=len(chunk)
                            if total>size:
                                raise ValueError("返回文件大于锁定大小。")
                            f.write(chunk)
                            if time.monotonic()-last>15:
                                print(f"  {total/size:.1%} ({total/1024**2:.1f} MiB)",flush=True)
                                last=time.monotonic()
                    if total!=size:
                        raise OSError("下载未完成，下次从断点继续。")
            if not check(part,size,sha):
                part.unlink(missing_ok=True)
                raise ValueError("文件大小或摘要与锁定版本不一致。")
            part.replace(dst)
            print(f"已校验 {dst.name}",flush=True)
            return
        except (OSError,ValueError, http.client.HTTPException):
            if attempt==2:
                raise
            time.sleep(2**attempt)

def install_runtime(models,offline=False):
    system=platform.system(); arch=platform.machine().lower()
    info=RUNTIMES.get((system,arch))
    if info is None:
        raise ValueError(f"没有为 {system}/{arch} 打包本地看图运行时。")
    variant,size,sha=info
    name=f"llama-{RELEASE}-bin-{variant}"
    archive=models/"runtime-cache"/name
    dst=models/"runtime"
    binary="llama-server.exe" if system=="Windows" else "llama-server"
    stamp=dst/".runtime-archive-sha256"
    if (dst/binary).is_file() and stamp.is_file():
        try:
            tag,exe_hash=stamp.read_text().strip().split()
            with (dst/binary).open("rb") as f:
                if tag==sha and hashlib.file_digest(f,"sha256").hexdigest()==exe_hash:
                    # The runtime is already unpacked and verified. Do not
                    # download its archive merely because the cache was removed.
                    print("复用已验证的本地 llama.cpp 运行时。",flush=True)
                    return
        except (ValueError,OSError):
            pass
    download(archive,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}",size,sha,offline)
    # Verified public archive. Isolate extraction and disallow escaping links or special files.
    with tempfile.TemporaryDirectory(dir=models,prefix=".llama-") as tmp_raw:
        temp=Path(tmp_raw)
        if archive.suffix==".zip":
            with zipfile.ZipFile(archive) as z:
                for m in z.infolist():
                    dest=(temp/m.filename).resolve()
                    if not dest.is_relative_to(temp) or stat.S_ISLNK(m.external_attr>>16):
                        raise ValueError("Windows 运行包包含异常路径。")
                z.extractall(temp)
        else:
            with tarfile.open(archive,"r:gz") as tar:
                tar.extractall(temp,filter="data")
        candidates=list(temp.rglob(binary))
        if len(candidates)!=1:
            raise ValueError("运行包中的服务器程序无法唯一定位。")
        code=candidates[0].parent
        if code==temp:
            copy=temp/"_staged"
            copy.mkdir()
            for file in tuple(temp.iterdir()):
                if file!=copy:
                    file.replace(copy/file.name)
            code=copy
        backup=None
        if dst.exists():
            backup=models/f"runtime-backup-{time.time_ns()}"
            dst.replace(backup)
        try:
            code.replace(dst)
            with (dst/binary).open("rb") as f:
                digest=hashlib.file_digest(f,"sha256").hexdigest()
            stamp.write_text(f"{sha} {digest}\n")
        except Exception:
            if backup and not dst.exists():
                backup.replace(dst)
            raise

TRAIN_REPO="Qwen/Qwen3-VL-8B-Instruct"
TRAIN_REV="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
TRAIN_FILES=(
    "chat_template.json","config.json","generation_config.json","merges.txt",
    "model-00001-of-00004.safetensors","model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors","model-00004-of-00004.safetensors",
    "model.safetensors.index.json","preprocessor_config.json","tokenizer.json",
    "tokenizer_config.json","video_preprocessor_config.json","vocab.json",
)


def validate_training_lock(rows):
    if not isinstance(rows,list) or len(rows)!=len(TRAIN_FILES):
        raise ValueError("训练模型清单不完整。")
    names=set()
    for group,repo,rev,name,size,sha in rows:
        if ((group,repo,rev)!=("qwen-original",TRAIN_REPO,TRAIN_REV)
                or name not in TRAIN_FILES or name in names or type(size) is not int or size<=0
                or len(sha) not in (40,64) or any(c not in "0123456789abcdef" for c in sha)
                or (name.endswith(".safetensors") and len(sha)!=64)):
            raise ValueError("训练模型元数据不符合固定版本。")
        names.add(name)
    return rows


def training_weights(models,offline=False):
    lock=models/".qwen-training-lock.json"
    if lock.exists():
        return validate_training_lock(json.loads(lock.read_text(encoding="utf-8")))
    if offline:
        raise ValueError("缺少原始 Qwen 训练权重清单。")
    from huggingface_hub import HfApi
    info=HfApi().model_info(TRAIN_REPO,revision=TRAIN_REV,files_metadata=True,token=False)
    if info.sha!=TRAIN_REV:
        raise ValueError("训练权重来源版本不匹配。")
    rows=[]
    for f in info.siblings:
        if f.rfilename not in TRAIN_FILES:
            continue
        sha=f.lfs.sha256 if f.lfs else f.blob_id
        rows.append(["qwen-original",TRAIN_REPO,TRAIN_REV,f.rfilename,f.size,sha])
    validate_training_lock(rows)
    tmp=lock.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    tmp.replace(lock)
    return rows


def weights_for(models,quality=True,training=True,offline=False):
    rows=json.loads((ROOT/"models.lock.json").read_text(encoding="utf-8"))
    if quality:
        rows.extend(json.loads((ROOT/"quality.lock.json").read_text(encoding="utf-8")))
    if training:
        rows.extend(training_weights(models,offline))
    return rows


def additional_bytes(models,rows):
    remaining=0
    for group,repo,rev,name,size,sha in rows:
        dst=models/group/name
        if dst.is_file() and dst.stat().st_size==size:
            # Full SHA verification still happens before launch.
            continue
        part=dst.with_name(dst.name+".part")
        partial=part.stat().st_size if part.is_file() else 0
        remaining+=size-min(partial,size)
    return remaining


def prepare(models,quality=True,training=True,offline=False):
    models.mkdir(parents=True,exist_ok=True)
    rows=weights_for(models,quality,training,offline)
    needed=additional_bytes(models,rows)
    if not offline and needed and shutil.disk_usage(models).free < needed+1024**3:
        raise ValueError(f"磁盘空间不足，仍需至少 {needed/1024**3+1:.1f} GiB 空闲空间（不含训练输出）。")
    for group,repo,rev,name,size,sha in rows:
        download(models/group/name,f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true",size,sha,offline)
    install_runtime(models,offline)
    (models/".full-ready").write_text(RELEASE+"\n")
    if quality:
        (models/".quality-ready").write_text(RELEASE+"\n")
    if training:
        (models/".training-ready").write_text(TRAIN_REV+"\n")
    print("模型及运行时资源已校验。",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",type=Path,default=ROOT/"models")
    ap.add_argument("--quality",action="store_true",help="额外安装 SDXL 和 Qwen3-VL 8B")
    ap.add_argument("--training",action="store_true",help="准备原始 Qwen Safetensors")
    ap.add_argument("--offline",action="store_true",help="只校验已有文件和已缓存的运行包")
    a=ap.parse_args()
    models=a.models.resolve();models.mkdir(parents=True,exist_ok=True)
    if sys.version_info<(3,12):
        raise ValueError("完整模式需要 Python 3.12 或更新版本。")
    prepare(models,quality=a.quality,training=a.training,offline=a.offline)

if __name__=="__main__":
    try: main()
    except (OSError,ValueError) as exc:
        sys.exit(f"资源准备未完成：{exc}")

