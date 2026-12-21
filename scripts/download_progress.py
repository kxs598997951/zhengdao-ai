"""Project-local download progress and source selection (no external dependencies)."""
import os
import time
from urllib.parse import urlsplit
import urllib.request

HF_MIRROR = "https://hf-mirror.com"
PYPI_MIRROR = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
PYPI = "https://pypi.org/simple"
USTC_RELEASE = "https://mirrors.ustc.edu.cn/github-release"
DIRECT_HOSTS = ("hf-mirror.com", "mirrors.tuna.tsinghua.edu.cn", "mirrors.ustc.edu.cn")

def mirrors_enabled():
    return os.environ.get("ZHENGDAO_OFFICIAL_ONLY") != "1"

def sources(url):
    """Only known mirrors, never arbitrary credential-bearing proxy URLs."""
    if mirrors_enabled():
        if url.startswith("https://huggingface.co/"):
            return (HF_MIRROR + url.removeprefix("https://huggingface.co"), url)
        if url.startswith("https://github.com/astral-sh/"):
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
        print(f"  {self.label} {state} | {amount(int(speed))}/s | ETA {eta}",flush=True)
        self.last=now
