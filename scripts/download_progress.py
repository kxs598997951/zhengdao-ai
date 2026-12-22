"""Project-local download progress and source selection (no external dependencies)."""
import os
import json
import socket
import time
import sys
import unicodedata
from urllib.parse import urlsplit, urlencode
import urllib.request

HF_MIRROR = "https://hf-mirror.com"
PYPI_MIRROR = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
PYPI = "https://pypi.org/simple"
USTC_RELEASE = "https://mirrors.ustc.edu.cn/github-release"
DIRECT_HOSTS = ("hf-mirror.com", "mirrors.tuna.tsinghua.edu.cn", "mirrors.ustc.edu.cn",
                "modelscope.cn", "www.modelscope.cn")
MODELSCOPE_REPOS = {
    "stable-diffusion-v1-5/stable-diffusion-inpainting": "benjamin-paine/stable-diffusion-v1-5-inpainting",
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1": "AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1",
    "Qwen/Qwen3-VL-2B-Instruct-GGUF": "Qwen/Qwen3-VL-2B-Instruct-GGUF",
    "Qwen/Qwen3-VL-8B-Instruct-GGUF": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
    "Qwen/Qwen3-VL-8B-Instruct": "Qwen/Qwen3-VL-8B-Instruct",
}

class PreparationIncomplete(RuntimeError):
    """Expected provisioning failure; a concise summary is enough on console."""

class RouteHealth:
    """A transport failure cools down the host, not individual HTTP 403/404 responses."""
    def __init__(self):
        self.until={}
    def available(self,url):
        return time.monotonic()>=self.until.get(urlsplit(url).hostname,0)
    def failed(self,url,exc):
        if isinstance(exc,urllib.error.HTTPError):
            return
        reason=getattr(exc,"reason",exc)
        if isinstance(reason,(TimeoutError,ConnectionError,socket.gaierror)) or getattr(reason,"winerror",None) in (10060,10061):
            self.until[urlsplit(url).hostname]=time.monotonic()+60
    def succeeded(self,url):
        self.until.pop(urlsplit(url).hostname,None)
    def reset(self):
        self.until.clear()

class ModelScopeCatalog:
    """An independent catalog is a candidate only when its size AND SHA match our lock."""
    def __init__(self):
        self.cache={}
    def candidate(self,url,size,sha):
        if not mirrors_enabled() or len(sha)!=64:
            return None
        parsed=urlsplit(url)
        if parsed.hostname!="huggingface.co" or "/resolve/" not in parsed.path:
            return None
        source_repo,rest=parsed.path.lstrip("/").split("/resolve/",1)
        repo=MODELSCOPE_REPOS.get(source_repo)
        if not repo or "/" not in rest:
            return None
        name=rest.split("/",1)[1]
        if repo not in self.cache:
            print(f"检查魔搭 ModelScope 可用文件清单：{repo}",flush=True)
            endpoint=f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
            try:
                with open_url(urllib.request.Request(endpoint,headers={"User-Agent":"ZhengdaoAI/0.1.5"}),timeout=12) as response:
                    data=json.loads(response.read(4*1024*1024+1))
                files=data["Data"]["Files"]
                self.cache[repo]={f["Path"]:(f.get("Size"),str(f.get("Sha256","")).lower())
                                  for f in files if isinstance(f,dict) and isinstance(f.get("Path"),str)}
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
                print(f"魔搭清单不可用，本次使用其他下载源：{exc}",flush=True)
                self.cache[repo]={}
        if self.cache[repo].get(name)!=(size,sha):
            return None
        query=urlencode({"Revision":"master","FilePath":name})
        return f"https://modelscope.cn/api/v1/models/{repo}/repo?{query}"


def mirrors_enabled():
    return os.environ.get("ZHENGDAO_OFFICIAL_ONLY") != "1"

def sources(url):
    """Try the working v0.1.4 endpoint first, then independent access variants.
    Raw URLs are only used for textual files, never model binaries.
    """
    if url.startswith("https://huggingface.co/"):
        plain=url.split("?",1)[0]
        text_file=plain.lower().endswith((".json",".txt",".model",".jinja"))
        paths=[url,plain]
        if text_file:
            paths.append(plain.replace("/resolve/","/raw/",1))
        result=[]
        if mirrors_enabled():
            result.extend(HF_MIRROR+p.removeprefix("https://huggingface.co") for p in paths)
        result.extend(paths)
        return tuple(dict.fromkeys(result))
    if mirrors_enabled() and url.startswith("https://github.com/astral-sh/"):
        return (USTC_RELEASE + url.removeprefix("https://github.com"), url)
    return (url,)

def open_url(request, timeout=30):
    # Mirror traffic should not consume an explicitly configured HTTP proxy's quota.
    # A system VPN in TUN/global mode can still intercept direct traffic.
    if urlsplit(request.full_url).hostname in DIRECT_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)

def package_env(direct=False):
    env = os.environ.copy()
    if direct:
        for key in list(env):
            if key.lower() in ("http_proxy", "https_proxy", "all_proxy", "pip_proxy"):
                env.pop(key)
        env["NO_PROXY"] = env["no_proxy"] = "*"
    return env

def amount(n):
    for unit,div in (("GiB",1024**3),("MiB",1024**2),("KiB",1024)):
        if n>=div:
            return f"{n/div:.2f} {unit}"
    return f"{n} B"

def duration(seconds):
    if seconds is None or seconds<0: return "--"
    seconds=int(seconds)
    h,rem=divmod(seconds,3600)
    m,s=divmod(rem,60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def display_width(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in text)


def fit_label(label, width):
    if display_width(label) <= width:
        return label
    result = ""
    for char in label:
        if display_width(result + char) > max(0, width - 3):
            break
        result += char
    return result + "." * min(3, width)


class ConsoleProgress:
    """Keep terminal redraws separate from ordinary newline-delimited logs."""
    def __init__(self, stream):
        self.stream = stream
        self.active = False
        self.previous = 0

    def update(self, label, state, rate, eta, done=False):
        if not self.stream.isatty():
            self.stream.write(f"  {label} {state} | {rate} | ETA {eta}\n")
            self.stream.flush()
            return
        try:
            width = max(1, os.get_terminal_size(self.stream.fileno()).columns - 1)
        except (OSError, ValueError, AttributeError):
            width = 79
        tail = f" {state} | {rate} | ETA {eta}"
        if display_width(tail) + 10 > width and state.startswith("["):
            tail = f" {state.split('] ', 1)[-1]} | {rate} | ETA {eta}"
        room = max(0, width - display_width(tail))
        line = fit_label(label, room) + tail if room else tail.lstrip()
        if display_width(line) > width:
            line = fit_label(line, width)
        length = display_width(line)
        self.stream.write("\r" + line + " " * max(0, min(self.previous, width) - length))
        self.stream.flush()
        self.active = True
        self.previous = length
        if done:
            self.finish()

    def finish(self):
        if self.active:
            self.stream.write("\n")
            self.stream.flush()
            self.active = False
            self.previous = 0


class Progress:
    def __init__(self,label,total,offset=0,interval=2):
        self.label,self.total,self.offset=label,total,offset
        self.interval=interval
        self.start=time.monotonic()
        self.last=self.start
        self.emit(offset,force=True)

    def emit(self,current,force=False):
        now=time.monotonic()
        if not force and now-self.last<self.interval and current!=self.total:
            return
        speed=max(0,current-self.offset)/max(now-self.start,0.001)
        if self.total:
            ratio=min(1,current/self.total)
            bar="#"*int(ratio*20)+"-"*(20-int(ratio*20))
            state=f"[{bar}] {ratio:6.1%} {amount(current)} / {amount(self.total)}"
            eta=duration((self.total-current)/speed) if speed else "--"
        else:
            state=amount(current)
            eta="--"
        rate = f"{amount(int(speed))}/s"
        if hasattr(sys.stdout, "write_progress"):
            sys.stdout.write_progress(self.label, state, rate, eta, bool(self.total and current >= self.total))
        else:
            print(f"  {self.label} {state} | {rate} | ETA {eta}", flush=True)
        self.last=now
