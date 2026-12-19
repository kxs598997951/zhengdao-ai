#!/usr/bin/env python3
"""Fetch pinned assets for the unified editor. Run once; no photo is a script input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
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
        return hashlib.file_digest(f,"sha256").hexdigest()==sha

def download(dst,url,size,sha,offline=False):
    if check(dst,size,sha):
        return
    if offline:
        raise ValueError(f"本地模型缺少或校验不通过：{dst.name}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    for attempt in range(2):
        fd,tmp_raw=tempfile.mkstemp(dir=dst.parent,prefix=".download-");tmp=Path(tmp_raw)
        try:
            with os.fdopen(fd,"wb") as f,urllib.request.urlopen(url,timeout=90) as resp:
                total=0; h=hashlib.sha256()
                while chunk:=resp.read(1024*1024):
                    total+=len(chunk)
                    if total>size:
                        raise ValueError("返回文件大于锁定大小。")
                    h.update(chunk);f.write(chunk)
                if total!=size or h.hexdigest()!=sha:
                    raise ValueError("文件大小或 SHA-256 与锁定版本不一致。")
            tmp.replace(dst)
            print(f"已校验 {dst.name}",flush=True)
            return
        except OSError:
            if attempt:
                raise
            time.sleep(1)
        finally:
            tmp.unlink(missing_ok=True)

def install_runtime(models,offline=False):
    system=platform.system(); arch=platform.machine().lower()
    info=RUNTIMES.get((system,arch))
    if info is None:
        raise ValueError(f"没有为 {system}/{arch} 打包本地看图运行时。")
    variant,size,sha=info
    name=f"llama-{RELEASE}-bin-{variant}"
    archive=models/"runtime-cache"/name
    download(archive,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}",size,sha,offline)
    dst=models/"runtime"
    binary="llama-server.exe" if system=="Windows" else "llama-server"
    stamp=dst/".runtime-archive-sha256"
    if (dst/binary).is_file() and stamp.is_file() and stamp.read_text().strip()==sha:
        return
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
        if dst.exists():
            raise ValueError("runtime 目录已存在但版本不同，先备份该目录再重新准备。")
        if code==temp:
            copy=temp/"_staged"
            copy.mkdir()
            for file in tuple(temp.iterdir()):
                if file!=copy:
                    file.replace(copy/file.name)
            code=copy
        code.replace(dst)
        stamp.write_text(sha+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",type=Path,default=ROOT/"models")
    ap.add_argument("--quality",action="store_true",help="额外安装 SDXL 和 Qwen3-VL 8B")
    ap.add_argument("--offline",action="store_true",help="只校验已有文件和已缓存的运行包")
    a=ap.parse_args()
    models=a.models.resolve();models.mkdir(parents=True,exist_ok=True)
    if sys.version_info<(3,12):
        raise ValueError("完整模式需要 Python 3.12 或更新版本。")
    weights=json.loads((ROOT/"models.lock.json").read_text())
    if a.quality:
        weights.extend(json.loads((ROOT/"quality.lock.json").read_text()))
    def work(row):
        group,repo,rev,name,size,sha=row
        download(models/group/name,f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true",size,sha,a.offline)
    with ThreadPoolExecutor(max_workers=1 if a.quality else 3) as pool:
        list(pool.map(work,weights))
    install_runtime(models,a.offline)
    (models/".full-ready").write_text(RELEASE+"\n")
    if a.quality:
        (models/".quality-ready").write_text(RELEASE+"\n")
    print("完整模式资源已校验。")

if __name__=="__main__":
    try: main()
    except (OSError,ValueError) as exc:
        sys.exit(f"资源准备未完成：{exc}")
