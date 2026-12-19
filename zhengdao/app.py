"""Local-only browser UI and file-based bridge for external editors."""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .core import Frame, encode, interpret, load_image, load_mask, perform, png, select_box
from .engines import Comfy, Lama, Vision

ROOT=Path(__file__).resolve().parent.parent
BUDGET=88_000_000
WEB=Path(__file__).with_name("web")
GATE=threading.BoundedSemaphore(1)


def config(path):
    with open(path,encoding="utf-8") as f:
        cfg=json.load(f)
    c=cfg["generation"]
    if not (128<=c["max_side"]<=2048 and 1<=c["steps"]<=80 and 10<=c["timeout_s"]<=900 and c["checkpoint"]):
        raise ValueError("生成配置的分辨率、步数、超时或模型名称无效。")
    if len(c.get("loras",[]))>4:
        raise ValueError("V0.1 最多挂载 4 个 LoRA。")
    return cfg


def b64(value):
    if not isinstance(value,str) or len(value)>BUDGET:
        raise ValueError("文件超出读取上限。")
    try:
        return base64.b64decode(value,validate=True)
    except (binascii.Error,ValueError) as exc:
        raise ValueError("文件传输格式无效。") from exc


def file_arg(value):
    return Path(value).read_bytes()


class Server(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True


class Handler(BaseHTTPRequestHandler):
    server_version="Zhengdao/0.1"

    def log_message(self,*_):
        pass

    def send(self,status,body,ctype="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def data(self,obj,status=200):
        self.send(status,json.dumps(obj,ensure_ascii=False).encode())

    def host_ok(self):
        port=self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}",f"localhost:{port}"}

    def do_GET(self):
        if not self.host_ok():
            return self.data({"error":"只接受本机页面。"},403)
        if self.path=="/api/status":
            return self.data({"lama":bool(self.server.lama),"comfy":bool(self.server.comfy),"vision":bool(self.server.vision)})
        assets={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
        if self.path not in assets:
            return self.data({"error":"找不到页面。"},404)
        file,kind=assets[self.path]
        self.send(200,(WEB/file).read_bytes(),kind+"; charset=utf-8")

    def do_POST(self):
        allowed_origin={"http://"+self.headers.get("Host","")}
        if not self.host_ok() or (self.headers.get("Origin") is not None and self.headers.get("Origin") not in allowed_origin):
            return self.data({"error":"请求不是来自本机工具页面。"},403)
        if self.headers.get_content_type()!="application/json":
            return self.data({"error":"请求格式无效。"},415)
        if self.path not in {"/api/preview","/api/select","/api/edit","/api/interpret"}:
            return self.data({"error":"找不到操作。"},404)
        try:
            n=int(self.headers.get("Content-Length",0))
            if not 0<n<=BUDGET:
                return self.data({"error":"文件太大；V0.1 原文件建议不超过 60 MB。"},413)
            self.connection.settimeout(40)
            req=json.loads(self.rfile.read(n))
            if not isinstance(req,dict):
                raise ValueError("请求数据格式无效。")
        except (ValueError,TimeoutError) as exc:
            return self.data({"error":str(exc)},400)
        if not GATE.acquire(blocking=False):
            return self.data({"error":"另一个任务正在处理，请稍后再试。"},429)
        try:
            self.dispatch(req)
        except (ValueError, KeyError, TypeError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            self.data({"error":str(exc)[:400]},400)
        except Exception as exc:
            print("处理未完成:",type(exc).__name__,file=sys.stderr)
            self.data({"error":"推理或编辑未完成，请检查本地引擎及模型兼容性。"},500)
        finally:
            GATE.release()

    def dispatch(self,req):
        if self.path=="/api/interpret":
            plan=interpret(req.get("prompt",""))
            if req.get("use_vision") is True:
                if not self.server.vision:
                    raise ValueError("未配置本地图像理解服务。")
                plan["description"]=self.server.vision.describe(load_image(b64(req["image"])),plan["prompt"])
            return self.data(plan)
        frame=load_image(b64(req["image"]))
        h,w=frame.rgb.shape[:2]
        if self.path=="/api/preview":
            image=Image.fromarray(frame.rgb)
            image.thumbnail((1600,1600),Image.Resampling.LANCZOS)
            self.send_response(200)
            raw=png(np.asarray(image),frame.icc)
            self.send_header("Content-Type","image/png")
            self.send_header("Content-Length",str(len(raw)))
            self.send_header("X-Image-Width",str(w)); self.send_header("X-Image-Height",str(h))
            self.send_header("Cache-Control","no-store"); self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.end_headers(); self.wfile.write(raw)
            return
        if self.path=="/api/select":
            mask=select_box(frame,req["box"])
            return self.send(200,png(mask.astype(np.uint8)*255),"image/png")
        mode=req["mode"]
        fmt=req.get("format","png")
        backend=self.server.lama if mode=="lama" else self.server.comfy
        # The editor explicitly marks its preview-sized masks; file bridge rejects dimensional mismatch.
        mask=load_mask(b64(req["mask"]),(w,h),resize=req.get("preview_mask") is True) if req.get("mask") else None
        result=perform(frame,mode,mask,offset=req.get("offset"),padding=req.get("padding"),
                       feather=req.get("feather",0),match=req.get("match") is True,backend=backend,
                       prompt=interpret(req["prompt"])["prompt"] if req.get("prompt") and mode in {"fill","outpaint"} else "")
        self.send(200,encode(result,fmt),"image/png" if fmt=="png" else "image/jpeg")


def setup(args):
    cfg=config(args.config)
    return (Lama(args.lama) if args.lama else None,
            Comfy(args.comfy,cfg) if args.comfy else None,
            Vision(args.ollama,cfg["vision"]["model"]) if getattr(args,"ollama",None) else None)


def main(argv=None):
    parser=argparse.ArgumentParser(prog="python -m zhengdao.app")
    subs=parser.add_subparsers(dest="cmd",required=True)
    serve=subs.add_parser("serve",help="启动本地编辑器")
    serve.add_argument("--port",type=int,default=8765)
    serve.add_argument("--open",action="store_true")
    serve.add_argument("--ollama",help="显式指定本机或受信局域网 Ollama")
    edit=subs.add_parser("edit",help="接收外部编辑器导出的原图和蒙版")
    edit.add_argument("--input",required=True);edit.add_argument("--mask");edit.add_argument("--output",required=True)
    edit.add_argument("--mode",choices=["remove","lama","clone","fill","extend-edge","outpaint"],required=True)
    edit.add_argument("--offset",type=int,nargs=2);edit.add_argument("--padding",type=int,nargs=4,metavar=("左","上","右","下"))
    edit.add_argument("--match",action="store_true");edit.add_argument("--feather",type=int,default=0)
    edit.add_argument("--prompt",default="")
    for sub in (serve,edit):
        sub.add_argument("--config",default=str(ROOT/"config.example.json"))
        sub.add_argument("--lama",help="本地、可信的 LaMa ONNX 文件")
        sub.add_argument("--comfy",help="显式指定本机或受信局域网 ComfyUI")
    args=parser.parse_args(argv)
    try:
        lama,comfy,vision=setup(args)
        if args.cmd=="serve":
            if not 1024<=args.port<=65535:
                raise ValueError("端口须在 1024–65535 之间。")
            with Server(("127.0.0.1",args.port),Handler) as server:
                server.lama,server.comfy,server.vision=lama,comfy,vision
                url=f"http://127.0.0.1:{args.port}/"
                print(f"正道的光 AI V0.1：{url}",flush=True)
                if args.open:
                    webbrowser.open(url)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        else:
            source=load_image(file_arg(args.input)); h,w=source.rgb.shape[:2]
            mask=load_mask(file_arg(args.mask),(w,h)) if args.mask else None
            res=perform(source,args.mode,mask,offset=args.offset,padding=args.padding,prompt=args.prompt,
                        feather=args.feather,match=args.match,backend=lama if args.mode=="lama" else comfy)
            dst=Path(args.output)
            fmt={".png":"png",".jpg":"jpg",".jpeg":"jpg"}.get(dst.suffix.lower())
            raw=encode(res,fmt)
            # Open exclusively to protect original and previous exports.
            with dst.open("xb") as f:
                f.write(raw)
            print(f"{dst}｜{res.rgb.shape[1]}×{res.rgb.shape[0]}")
        return 0
    except (KeyError,TypeError,ValueError,OSError,cv2.error,Image.DecompressionBombError) as exc:
        print(f"未完成：{exc}",file=sys.stderr)
        return 1

if __name__=="__main__":
    sys.exit(main())
