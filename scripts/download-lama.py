#!/usr/bin/env python3
"""Opt-in download of one pinned model; no image inputs or telemetry."""
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

REV="c3c0c9e468934d62e79c329e35d82dd09ff8c444"
URL=f"https://huggingface.co/Carve/LaMa-ONNX/resolve/{REV}/lama_fp32.onnx"
SHA="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"

def main():
    target=Path(sys.argv[1] if len(sys.argv)>1 else "models/lama_fp32.onnx")
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()==SHA:
                print(target,"已存在，校验通过"); return
        raise SystemExit("目标文件已存在但摘要不符，未覆盖。")
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=".lama-",dir=target.parent)
    try:
        with os.fdopen(fd,"wb") as out,urllib.request.urlopen(URL,timeout=45) as response:
            total=0; h=hashlib.sha256()
            while chunk:=response.read(1024*1024):
                total+=len(chunk)
                if total>220_000_000:
                    raise ValueError("模型大于预期，已停止。")
                h.update(chunk); out.write(chunk)
            if h.hexdigest()!=SHA:
                raise ValueError("模型 SHA-256 不符，未安装。")
        os.link(name,target)
        print(target,"下载并校验成功")
    finally:
        Path(name).unlink(missing_ok=True)

if __name__=="__main__":main()
