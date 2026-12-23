#!/usr/bin/env python3
"""Fetch pinned assets for the unified editor. Run once; no photo is a script input."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
import zipfile

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
from download_progress import (Progress, amount, open_url, sources, RouteHealth,
                               ModelScopeCatalog, PreparationIncomplete)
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


def seed_config(dst,size,sha):
    """Only materialize machine-readable bundled constants that match the original lock."""
    if size>65536:
        return False
    seeds=json.loads((ROOT/"scripts"/"seed-configs.json").read_text(encoding="utf-8"))
    raw=seeds.get(sha)
    if not isinstance(raw,str):
        return False
    data=raw.encode("utf-8")
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:
        return False
    dst.parent.mkdir(exist_ok=True,parents=True)
    # Don't replace an existing partial file until the local seed has been validated.
    tmp=dst.with_name(dst.name+".seed.tmp")
    tmp.write_bytes(data)
    tmp.replace(dst)
    print(f"内置配置已校验并补齐：{dst.name}（{size} 字节，零网络下载）",flush=True)
    return True


def download(dst,url,size,sha,offline=False,*,health=None,catalog=None):
    if dst.is_file() and dst.stat().st_size==size:
        print(f"检查本地文件 {dst.name}（校验完整性，不下载）",flush=True)
    if check(dst,size,sha):
        print(f"复用 {dst.name}",flush=True)
        return
    if seed_config(dst,size,sha):
        return
    part=dst.with_name(dst.name+".part")
    if check(part,size,sha):
        part.replace(dst)
        print(f"复用完整断点 {dst.name}",flush=True)
        return
    if offline:
        raise ValueError(f"本地模型缺少或校验不通过：{dst.name}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    routes=list(sources(url))
    if catalog is not None:
        candidate=catalog.candidate(url,size,sha)
        if candidate and candidate not in routes:
            # Keep the already proven HF mirror first. Use the verified domestic
            # catalog candidate before requests to the official overseas host.
            pos=next((i for i,r in enumerate(routes) if urlsplit(r).hostname=="huggingface.co"),len(routes))
            routes.insert(pos,candidate)
            print("魔搭文件元数据与锁定大小、SHA-256 一致，已加入候选源。",flush=True)
    route_count=len(routes)
    attempts=max(6,route_count)
    rejected=set()
    no_range=[]
    last_error=OSError("各下载源暂不可用（网络冷却中）。")
    # Reserve one bounded extra attempt to restart a known accessible, non-Range
    # source only after every other candidate has had a chance to resume.
    for attempt in range(attempts+1):
        restarting=attempt==attempts
        if restarting:
            if not no_range:
                break
            source=no_range[0]
        else:
            source=routes[attempt%route_count]
        if source in rejected or (not restarting and source in no_range) or (health is not None and not health.available(source)):
            continue
        host=urlsplit(source).hostname
        try:
            offset=part.stat().st_size if part.exists() else 0
            if offset>size or (offset==size and not check(part,size,sha)):
                print("未完成文件校验不符，只重下当前文件。",flush=True)
                part.unlink()
                offset=0
            if offset<size:
                if shutil.disk_usage(dst.parent).free < size-offset:
                    raise OSError("磁盘空间不足，无法完成当前文件。")
                print(f"连接 {host}（尝试 {attempt+1}/{attempts+1}）：{dst.name}，"
                      f"已保留 {amount(offset)} / {amount(size)}；连接/读取超时 25 秒。",flush=True)
                print(f"  地址：{source}",flush=True)
                request=urllib.request.Request(source,headers={"Accept-Encoding":"identity",
                    "User-Agent":"ZhengdaoAI/0.1.7",
                    **({"Range":f"bytes={offset}-"} if offset else {})})
                with open_url(request,timeout=25) as resp:
                    if health is not None: health.succeeded(source)
                    if resp.status==206:
                        match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",resp.headers.get("Content-Range",""))
                        if not match or tuple(map(int,match.groups()))!=(offset,size-1,size):
                            raise ValueError("服务端返回了错误的断点位置或文件大小。")
                    elif resp.status==200:
                        if offset:
                            if not restarting:
                                no_range.append(source)
                                raise ValueError("当前源不支持断点续传，先尝试其他下载源。")
                            print("可用源仍不支持断点续传；仅此文件从头下载。",flush=True)
                            offset=0
                            if shutil.disk_usage(dst.parent).free+part.stat().st_size<size:
                                raise OSError("磁盘空间不足，无法重下当前文件。")
                    else:
                        raise ValueError(f"意外 HTTP 状态 {resp.status}")
                    length=resp.headers.get("Content-Length")
                    if length is not None and int(length)!=size-offset:
                        raise ValueError("服务端文件长度与锁定清单不一致。")
                    total=offset
                    progress=Progress(dst.name,size,offset)
                    with part.open("ab" if offset else "wb") as f:
                        read=getattr(resp,"read1",resp.read)
                        while chunk:=read(256*1024):
                            if total+len(chunk)>size:
                                raise ValueError("返回文件大于锁定大小。")
                            f.write(chunk)
                            total+=len(chunk)
                            progress.emit(total)
                    if total!=size:
                        raise OSError("连接中断，已保留收到的数据。")
            print(f"正在校验 {dst.name}（{amount(size)}）…",flush=True)
            if not check(part,size,sha):
                part.unlink(missing_ok=True)
                rejected.add(source)
                raise ValueError("文件大小或摘要与锁定版本不一致，只重下当前文件。")
            part.replace(dst)
            print(f"已校验 {dst.name}",flush=True)
            return
        except (OSError,ValueError,http.client.HTTPException) as exc:
            last_error=exc
            if health is not None: health.failed(source,exc)
            if isinstance(exc,urllib.error.HTTPError):
                if exc.code in (401,403,404,410):
                    rejected.add(source)
                exc.close()
            if attempt<attempts:
                delay=min(2**(attempt//route_count),4)
                print(f"下载失败（{host}）：{exc}；{delay} 秒后自动换源/重试。",flush=True)
                time.sleep(delay)
    print(f"本轮暂未完成：{dst.name}；保留断点，交给下载队列后续补齐。",flush=True)
    raise last_error

def install_runtime(models,offline=False,*,health=None):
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
    download(archive,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}",size,sha,offline,health=health)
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

CUDA_ARCHIVES = (
    ("llama-b13509-bin-win-cuda-12.4-x64.zip",407798673,"088bf192c0bc6c0d51b3d2a136d0244666c8f2e131017de08a9f34b24b1ef399"),
    ("cudart-llama-bin-win-cuda-12.4-x64.zip",391443627,"8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
)


def install_cuda_runtime(models, offline=False, *, health=None):
    dst = models/"runtime-cuda"
    stamp = dst/".verified-files.json"
    if stamp.is_file():
        try:
            record = json.loads(stamp.read_text(encoding="utf-8"))
            if record["release"] == RELEASE and record["files"] and "llama-server.exe" in record["files"]:
                if all((dst/name).is_file() and check(dst/name, item[0], item[1])
                       for name,item in record["files"].items() if Path(name).name == name) and all(Path(n).name == n for n in record["files"]):
                    print("复用已验证 CUDA 视觉运行时。",flush=True)
                    return
        except (OSError, ValueError, KeyError, TypeError):
            pass
    with tempfile.TemporaryDirectory(dir=models,prefix=".cuda-runtime-") as raw:
        stage=Path(raw)/"stage"
        stage.mkdir()
        for name,size,sha in CUDA_ARCHIVES:
            archive=models/"runtime-cache"/name
            download(archive,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}",
                     size,sha,offline,health=health)
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    if not (stage/member.filename).resolve().is_relative_to(stage) or stat.S_ISLNK(member.external_attr>>16):
                        raise ValueError("CUDA 运行包包含异常路径。")
                    if member.is_dir():
                        continue
                    name=Path(member.filename).name
                    target=stage/name
                    if target.exists():
                        raise ValueError("CUDA 运行包文件重名："+name)
                    with z.open(member) as src, target.open("wb") as out:
                        shutil.copyfileobj(src,out)
        if not (stage/"llama-server.exe").is_file():
            raise ValueError("CUDA 运行包缺少服务器程序。")
        files={}
        for p in stage.iterdir():
            with p.open("rb") as f:
                files[p.name]=[p.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest()]
        (stage/".verified-files.json").write_text(json.dumps({"release":RELEASE,"files":files}),encoding="utf-8")
        backup=None
        if dst.exists():
            backup=models/f"runtime-cuda-backup-{time.time_ns()}"
            dst.replace(backup)
        try:
            stage.replace(dst)
        except Exception:
            if backup and not dst.exists():
                backup.replace(dst)
            raise


TRAIN_REPO="Qwen/Qwen3-VL-4B-Instruct"
TRAIN_REV="ebb281ec70b05090aa6165b016eac8ec08e71b17"
TRAIN_FILES=(
    "chat_template.json","config.json","generation_config.json","merges.txt",
    "model-00001-of-00002.safetensors","model-00002-of-00002.safetensors",
    "model.safetensors.index.json","preprocessor_config.json","tokenizer.json",
    "tokenizer_config.json","video_preprocessor_config.json","vocab.json",
)


def validate_training_lock(rows):
    if not isinstance(rows,list) or len(rows)!=len(TRAIN_FILES):
        raise ValueError("训练模型清单不完整。")
    names=set()
    for group,repo,rev,name,size,sha in rows:
        if ((group,repo,rev)!=("qwen4-original",TRAIN_REPO,TRAIN_REV)
                or name not in TRAIN_FILES or name in names or type(size) is not int or size<=0
                or len(sha) not in (40,64) or any(c not in "0123456789abcdef" for c in sha)
                or (name.endswith(".safetensors") and len(sha)!=64)):
            raise ValueError("训练模型元数据不符合固定版本。")
        names.add(name)
    return rows


def training_weights(models,offline=False):
    # Separate 4B lock and folder. Never load the previous 8B cached manifest.
    return validate_training_lock(json.loads((ROOT/"vision-training.lock.json").read_text(encoding="utf-8")))


def weights_for(models,quality=True,training=False,offline=False,profile=None):
    rows=json.loads((ROOT/"models.lock.json").read_text(encoding="utf-8"))
    if profile is not None and profile["vision"] != "qwen4":
        rows = [r for r in rows if r[0] != "qwen4"]
        rows.extend(r for r in json.loads((ROOT/"vision-alternatives.lock.json").read_text(encoding="utf-8")) if r[0] == profile["vision"])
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


class DownloadQueue:
    """Persist only pending task identities and errors; never trust a prior success
    record as proof of integrity. Each row is verified against the current lock.
    """
    def __init__(self,models,offline=False):
        self.models,self.offline=models,offline
        self.path=models/".download-queue.json"
        try:
            old=json.loads(self.path.read_text(encoding="utf-8"))
            self.pending={k:str(v) for k,v in old.get("pending",{}).items()}
        except (OSError,ValueError,TypeError,AttributeError):
            self.pending={}
        self.previous=set(self.pending)
        self.health=RouteHealth()
        self.catalog=ModelScopeCatalog()
        self.failed={}
        self.completed=set()
        self.total={}
    def save(self):
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version":1,"pending":self.pending},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tmp.replace(self.path)
    def task(self,key,action,size=0):
        self.total[key]=size
        self.pending[key]="等待完成（中断后自动恢复）"
        self.save()
        try:
            action()
        except (OSError,ValueError,http.client.HTTPException,RuntimeError) as exc:
            reason=str(exc)
            self.pending[key]=reason
            self.failed[key]=(action,size)
            print(f"暂时跳过 {key}：{reason}；继续其他任务。",flush=True)
        else:
            self.pending.pop(key,None)
            self.failed.pop(key,None)
            self.completed.add(key)
        self.save()
        done=sum(self.total[key] for key in self.completed)
        print(f"队列进度：已校验 {len(self.completed)}/{len(self.total)} 个已发现任务、"
              f"{amount(done)}；当前待补齐 {len(self.failed)} 个。",flush=True)
    def retry(self):
        if not self.failed:
            return
        print(f"\n[集中补齐] 第一轮结束，重新尝试 {len(self.failed)} 个未完成任务。",flush=True)
        # Give previously unreachable hosts another chance, with a fresh cooldown.
        self.health.reset()
        self.catalog.cache.clear()
        for key,(action,size) in list(self.failed.items()):
            self.task(key,action,size)
    def finish(self):
        # Stale keys from a different manifest do not count as missing resources.
        self.pending={k:v for k,v in self.pending.items() if k in self.failed}
        self.save()
        if self.failed:
            print(f"\n模型准备尚未完成：{len(self.completed)} 项已校验，{len(self.failed)} 项待补齐。",flush=True)
            for key in self.failed:
                print(f"  - {key}：{self.pending[key]}",flush=True)
            print("已完成文件和可用断点均保留。下一次启动自动优先处理未完成文件，无需重装。",flush=True)
            raise PreparationIncomplete(f"仍有 {len(self.failed)} 项资源缺失，尚不能启动完整工作台。"
                                        f"详细清单：{self.path}")

def prepare_group(models,rows,label,offline=False,*,queue):
    total=sum(row[4] for row in rows)
    needed=additional_bytes(models,rows)
    print(f"{label}：{len(rows)} 个文件，合计 {amount(total)}，预计仍需下载 {amount(needed)}（校验后确认）。",flush=True)
    if not offline and needed and shutil.disk_usage(models).free < needed+1024**3:
        raise PreparationIncomplete(f"磁盘空间不足，仍需至少 {needed/1024**3+1:.1f} GiB 空闲空间（不含训练输出）。")
    # Previous failures have priority even if the last process was interrupted.
    rows=sorted(rows,key=lambda row: f"{row[0]}/{row[3]}" not in queue.previous)
    queue.total.update({f"{row[0]}/{row[3]}":row[4] for row in rows})
    for index,(group,repo,rev,name,size,sha) in enumerate(rows,1):
        key=f"{group}/{name}"
        print(f"\n[{label} {index}/{len(rows)}] {key}",flush=True)
        def action(group=group,repo=repo,rev=rev,name=name,size=size,sha=sha):
            download(models/group/name,f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true",
                     size,sha,offline,health=queue.health,catalog=queue.catalog)
        queue.task(key,action,size)

def local_xl_problem(models):
    """Verify existing files without repairing, deleting or downloading anything."""
    rows = json.loads((ROOT/"quality.lock.json").read_text(encoding="utf-8"))
    if not rows:
        return "SDXL 文件清单为空"
    for group, _, _, name, size, sha in rows:
        path = models/group/name
        try:
            if not check(path, size, sha):
                return f"{group}/{name} 缺失或校验失败"
        except OSError as exc:
            return f"{name} 无法读取：{exc}"
    return ""


def prepare(models,quality=True,training=False,offline=False,profile=None):
    models.mkdir(parents=True,exist_ok=True)
    queue=DownloadQueue(models,offline)
    # No old success marker can represent the current integrity recheck.
    for marker in (".full-ready",".quality-ready",".training-ready"):
        (models/marker).unlink(missing_ok=True)
    print(f"本次视觉模型：{profile['vision'] if profile else 'qwen4'}；本次允许补齐 SDXL：{quality}。保留其他模型及断点。",flush=True)
    if not training:
        print("本次只准备编辑所需资源，不下载原始训练权重。",flush=True)
    prepare_group(models,weights_for(models,quality,False,offline,profile=profile),"推理模型",offline,queue=queue)
    from zhengdao import sam_assets
    prepare_group(models, [[sam_assets.GROUP,sam_assets.REPO,sam_assets.REV,sam_assets.WEIGHT,
                           sam_assets.WEIGHT_SIZE,sam_assets.WEIGHT_SHA]],
                  "SAM2.1 精细分割",offline,queue=queue)
    queue.task("sam2.1-tiny/固定配置",lambda:sam_assets.prepare_configs(models/sam_assets.GROUP,offline))
    print("\n[本地视觉运行时]",flush=True)
    queue.task("runtime/llama.cpp",lambda:install_runtime(models,offline,health=queue.health))
    if training:
        # The metadata task includes preparing its discovered files, but those
        # files have their own independent failures and are retried individually.
        def training_tasks():
            rows=training_weights(models,offline)
            prepare_group(models,rows,"训练模型",offline,queue=queue)
        queue.task("training/4B 固定版本清单",training_tasks)
    if not offline:
        queue.retry()
    queue.finish()
    (models/".full-ready").write_text(RELEASE+"\n")
    if quality:
        (models/".quality-ready").write_text(RELEASE+"\n")
    if training:
        (models/".training-ready").write_text(TRAIN_REV+"\n")
    if profile is not None and profile["hardware"]["device"] == "cuda" and platform.system() == "Windows" and platform.machine().lower() == "amd64":
        try:
            install_cuda_runtime(models,offline,health=queue.health)
        except (OSError, ValueError, PreparationIncomplete, zipfile.BadZipFile) as exc:
            print("CUDA 视觉运行时未准备完成，保留 CPU 备用："+str(exc),flush=True)
    if profile is not None:
        profile = dict(profile)
        if not quality and profile["hardware"]["device"] in ("cuda","mps"):
            print("检查本地 SDXL（仅校验，不下载）…", flush=True)
            problem = local_xl_problem(models)
            profile["local_sdxl"] = not problem
            profile["sdxl_problem"] = problem
            print(problem or "本地 SDXL 校验通过，编辑时重新评估资源。", flush=True)
        target = models/".deployment.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    print("模型及运行时资源已校验。",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",type=Path,default=ROOT/"models")
    ap.add_argument("--quality",action="store_true",help="额外安装 SDXL（视觉模型已默认使用 4B）")
    ap.add_argument("--training",action="store_true",help="额外准备原始 Qwen 4B Safetensors（仅明确需要视觉训练时使用）")
    ap.add_argument("--offline",action="store_true",help="只校验已有文件和已缓存的运行包")
    a=ap.parse_args()
    models=a.models.resolve();models.mkdir(parents=True,exist_ok=True)
    if sys.version_info<(3,12):
        raise ValueError("完整模式需要 Python 3.12 或更新版本。")
    prepare(models,quality=a.quality,training=a.training,offline=a.offline)

if __name__=="__main__":
    try: main()
    except (OSError,ValueError,PreparationIncomplete) as exc:
        sys.exit(f"资源准备未完成：{exc}")

