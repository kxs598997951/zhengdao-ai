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

from . import __version__, versioned_html
from .core import Frame, encode, interpret, load_image, load_mask, perform, png, select_box
from .engines import Comfy, Lama, Vision
from .intent import resolve_intent
from .service import Studio
from .deployment import vision_paths
from .local_engines import LocalDiffusion, ManagedVision, SD_SAFETENSORS, decode_plan

ROOT=Path(__file__).resolve().parent.parent
BUDGET=88_000_000
WEB=Path(__file__).with_name("web")
GATE=threading.BoundedSemaphore(1)
QUALITY_ROUTES={"/api/quality","/api/reference","/api/accept","/api/render"}


def config(path):
    with open(path,encoding="utf-8") as f:
        cfg=json.load(f)
    c=cfg["generation"]
    if not (128<=c["max_side"]<=2048 and 1<=c["steps"]<=80 and 10<=c["timeout_s"]<=900 and c["checkpoint"]):
        raise ValueError("生成配置的分辨率、步数、超时或模型名称无效。")
    if len(c.get("loras",[]))>4:
        raise ValueError("最多挂载 4 个 LoRA。")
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
    studio=None
    learning=None
    jobs=None
    versions=None
    evaluations=None
    daemon_threads=True
    allow_reuse_address=True


class Handler(BaseHTTPRequestHandler):
    server_version=f"Zhengdao/{__version__}"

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
            return self.data({"version":__version__,"quality":self.server.studio.status() if self.server.studio else None, "lama":bool(self.server.lama),"comfy":bool(self.server.comfy),"generation":("comfy" if self.server.comfy else "sd15" if self.server.diffusion else None),"vision":bool(self.server.vision)})
        if self.path=="/api/learning/evaluation" and self.server.evaluations:
            return self.data(self.server.evaluations.status())
        if self.path=="/api/learning/job" and self.server.jobs:
            return self.data(self.server.jobs.status())
        if self.path.startswith("/api/learning/thumbnail/") and self.server.learning:
            try:
                return self.send(200,self.server.learning.thumbnail(self.path.rsplit("/",1)[-1]),"image/jpeg")
            except (ValueError,OSError):
                return self.data({"error":"素材不存在"},404)
        assets={"/learning.js":("learning.js","text/javascript"),"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
        if self.path not in assets:
            return self.data({"error":"找不到页面。"},404)
        file,kind=assets[self.path]
        body=(WEB/file).read_bytes()
        self.send(200,versioned_html(body) if file=="index.html" else body,kind+"; charset=utf-8")

    def do_POST(self):
        allowed_origin={"http://"+self.headers.get("Host","")}
        if not self.host_ok() or (self.headers.get("Origin") is not None and self.headers.get("Origin") not in allowed_origin):
            return self.data({"error":"请求不是来自本机工具页面。"},403)
        if self.headers.get_content_type()!="application/json":
            return self.data({"error":"请求格式无效。"},415)
        if self.path not in {"/api/preview","/api/select","/api/edit","/api/interpret","/api/learning",*QUALITY_ROUTES}:
            return self.data({"error":"找不到操作。"},404)
        try:
            n=int(self.headers.get("Content-Length",0))
            if not 0<n<=BUDGET:
                return self.data({"error":"文件太大；原文件建议不超过 60 MB。"},413)
            self.connection.settimeout(40)
            req=json.loads(self.rfile.read(n))
            if not isinstance(req,dict):
                raise ValueError("请求数据格式无效。")
        except (ValueError,TimeoutError) as exc:
            return self.data({"error":str(exc)},400)
        if not GATE.acquire(blocking=False):
            return self.data({"error":"另一个任务正在处理，请稍后再试。"},429)
        try:
            if (self.server.jobs and self.server.jobs.busy()) or (self.server.evaluations and self.server.evaluations.busy()):
                return self.data({"error":"训练正在运行，请等待完成。"},429)
            if self.server.jobs and not (self.path=="/api/learning" and req.get('action') in ('train','resume','evaluate','retry_evaluation')):
                from .job_guard import lease
                with lease(self.server.jobs.lock):
                    self.dispatch(req)
            else:
                self.dispatch(req)
        except (ValueError, KeyError, TypeError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            self.data({"error":str(exc)[:400]},400)
        except Exception as exc:
            print("处理未完成:",type(exc).__name__,file=sys.stderr)
            self.data({"error":"推理或编辑未完成，请检查本地引擎及模型兼容性。"},500)
        finally:
            GATE.release()

    def vision_plan(self,frame,prompt,mode=None):
        if isinstance(self.server.diffusion,LocalDiffusion):
            self.server.diffusion.release()
        v=self.server.vision
        inferred=v.describe(frame,prompt,requested_mode=mode) if isinstance(v,ManagedVision) else v.describe(frame,prompt)
        return inferred if isinstance(inferred,dict) else decode_plan(inferred)

    def dispatch(self,req):
        if self.path=="/api/learning":
            if not self.server.learning:
                raise ValueError("学习中心未配置")
            if req["action"]=="train":
                if not self.server.learning.database.is_file():
                    raise ValueError("请先导入素材")
                for engine in (self.server.diffusion,self.server.lama):
                    if engine: engine.release()
                return self.data(self.server.jobs.start(self.server.learning.database,req))
            if req["action"]=="resume":
                for engine in (self.server.diffusion,self.server.lama):
                    if engine: engine.release()
                return self.data(self.server.jobs.resume(req["name"]))
            if req["action"] in ("evaluate","retry_evaluation"):
                for engine in (self.server.diffusion,self.server.lama):
                    if engine: engine.release()
                return self.data(self.server.evaluations.start(req,retry=req['id'] if req['action']=='retry_evaluation' else None))
            if req["action"] in ("versions","report","approve","activate","rollback"):
                return self.data(self.server.versions.dispatch(req["action"],req))
            if req["action"]=="hardware":
                from .hardware import probe_isolated
                return self.data(probe_isolated().status())
            if req["action"]=="job":
                return self.data(self.server.jobs.status(req.get("name")))
            return self.data(self.server.learning.dispatch(req["action"],req))
        if self.path in QUALITY_ROUTES:
            if not self.server.studio:
                raise ValueError("未配置高质量工作台。")
            return self.server.studio.handle(self,req,b64)
        if self.path=="/api/interpret":
            plan=interpret(req.get("prompt",""))
            if req.get("use_vision") is True:
                if not self.server.vision:
                    raise ValueError("未配置本地图像理解服务。")
                plan=resolve_intent(plan["prompt"],load_image(b64(req["image"])),self.vision_plan)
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
        backend=self.server.lama if mode=="lama" else self.server.comfy or self.server.diffusion
        prompt=interpret(req["prompt"])["prompt"] if req.get("prompt") and mode in {"fill","outpaint"} else ""
        prompt_for_model=req.get("generation_prompt")
        if mode in {"fill","outpaint"} and isinstance(prompt_for_model,str) and prompt_for_model.strip():
            prompt=prompt_for_model.strip()[:256]
        elif mode in {"fill","outpaint"} and re.search(r"[\u3400-\u9fff]",prompt) and self.server.vision:
            # Visual translation for diffusion, never changes mask, dimensions, or operation.
            ask=("请只为"+("生成式扩图" if mode=="outpaint" else "生成式填充")+"编写英文提示。用户原话："+prompt)
            vis=self.vision_plan(frame,ask,mode)
            if vis.get("model_mode")==mode and vis.get("generation_prompt"):
                prompt=vis["generation_prompt"]
            elif isinstance(self.server.diffusion,LocalDiffusion) and not self.server.comfy:
                raise ValueError("没有得到与选定操作一致的英文生成提示，请先点「看图理解」核对，或输入英文描述。")
        # The editor explicitly marks its preview-sized masks; file bridge rejects dimensional mismatch.
        mask=load_mask(b64(req["mask"]),(w,h),resize=req.get("preview_mask") is True) if req.get("mask") else None
        result=perform(frame,mode,mask,offset=req.get("offset"),padding=req.get("padding"),
                       feather=req.get("feather",0),match=req.get("match") is True,backend=backend,
                       prompt=prompt)
        self.send(200,encode(result,fmt),"image/png" if fmt=="png" else "image/jpeg")


def setup(args):
    cfg=config(args.config)
    models=Path(args.models)
    lama_path=Path(args.lama) if args.lama else models/"lama"/"lama_fp32.onnx"
    sd_path=Path(args.local_diffusion) if args.local_diffusion else models/"sd15"
    comfy=Comfy(args.comfy,cfg) if args.comfy else None
    diffusion=LocalDiffusion(sd_path,cfg["local_generation"]) if (args.local_diffusion or all((sd_path/f).is_file() for f in ("model_index.json",*SD_SAFETENSORS))) and not comfy else None
    binary=models/"runtime"/("llama-server.exe" if sys.platform=="win32" else "llama-server")
    qwen_model,qwen_mm=vision_paths(models)
    vision=(Vision(args.ollama,cfg["vision"]["model"]) if getattr(args,"ollama",None) else
            ManagedVision(binary,qwen_model,qwen_mm) if all(x.is_file() for x in (binary,qwen_model,qwen_mm)) else None)
    return (Lama(lama_path) if args.lama or lama_path.is_file() else None,comfy,diffusion,vision)


def main(argv=None):
    parser=argparse.ArgumentParser(prog="python -m zhengdao.app")
    subs=parser.add_subparsers(dest="cmd",required=True)
    serve=subs.add_parser("serve",help="启动本地编辑器")
    serve.add_argument("--port",type=int,default=8765)
    serve.add_argument("--personal-dir",type=Path,default=Path.home()/".zhengdao-ai",help="本地参考库和认可样本目录")
    serve.add_argument("--adapter",type=Path,help="实验对照专用 SDXL LoRA，不代表正式批准")
    serve.add_argument("--registry",type=Path,help="正式权重注册表，默认在 personal-dir 内")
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
        sub.add_argument("--models",default=str(ROOT/"models"),help="整合模型目录")
        sub.add_argument("--local-diffusion",help="加载已有的同结构本地 SD1.5 inpainting 权重")
        sub.add_argument("--lama",help="本地、可信的 LaMa ONNX 文件")
        sub.add_argument("--comfy",help="显式指定本机或受信局域网 ComfyUI")
    args=parser.parse_args(argv)
    try:
        lama,comfy,diffusion,vision=setup(args)
        if args.cmd=="serve":
            if not 1024<=args.port<=65535:
                raise ValueError("端口须在 1024–65535 之间。")
            from .inference_binding import selection
            selected = selection(args.models, args.personal_dir, generation_registry=args.registry, generation_override=args.adapter)
            with Server(("127.0.0.1",args.port),Handler) as server:
                server.studio=Studio(args.models,**selected)
                from .learning_center import LearningCenter
                server.learning=LearningCenter(selected["data_dir"],vision if isinstance(vision,ManagedVision) else None)
                from .learning_jobs import Jobs
                server.jobs=Jobs(selected["data_dir"],args.models)
                from .learning_versions import Versions
                server.versions=Versions(selected["data_dir"],args.models,server.jobs)
                from .evaluation_jobs import Evaluations
                server.evaluations=Evaluations(server.jobs)
                server.lama,server.comfy,server.diffusion,server.vision=lama,comfy,diffusion,vision
                url=f"http://127.0.0.1:{args.port}/"
                print(f"正道的光 AI V{__version__}：{url}",flush=True)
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
                        feather=args.feather,match=args.match,backend=lama if args.mode=="lama" else comfy or diffusion)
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

