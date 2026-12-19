"""Optional inference engines; core applies the same pixel guard to every candidate."""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .core import png

ROOT = Path(__file__).resolve().parent.parent


def endpoint(value):
    p=urllib.parse.urlsplit(value)
    if p.scheme not in {"http","https"} or p.username or p.password or p.path not in ("","/") or p.query or p.fragment:
        raise ValueError("推理地址须为 http(s)://IP:端口，不带路径或凭据。")
    host=p.hostname
    try:
        ip=ipaddress.ip_address(host)
        permitted=ip.is_loopback or (ip.version==4 and any(ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16"))) or (ip.version==6 and ip in ipaddress.ip_network("fc00::/7"))
    except ValueError:
        permitted=host=="localhost"
    if not permitted:
        raise ValueError("仅接受本机或明确配置的局域网推理地址。")
    return value.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())


def fetch(base,path,data=None,ctype="application/json",timeout=45):
    request=urllib.request.Request(base+path,data=data,headers={"Content-Type":ctype} if data is not None else {})
    try:
        with OPENER.open(request,timeout=timeout) as resp:
            result=resp.read(32_000_001)
            if len(result)>32_000_000:
                raise ValueError("推理服务返回过大的结果。")
            return result
    except urllib.error.HTTPError as exc:
        raise ValueError(f"推理服务返回 HTTP {exc.code}（{path.split('?')[0]}）。请检查模型及服务日志。") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ValueError("推理服务无法连接或响应超时。") from exc


def getjson(base,path,obj=None,timeout=45):
    return json.loads(fetch(base,path,None if obj is None else json.dumps(obj).encode(),timeout=timeout))


class Lama:
    def __init__(self,weights):
        self.weights=Path(weights).resolve(strict=True); self._session=None
        self.lock=threading.Lock()

    def release(self):
        with self.lock:
            self._session=None

    def generate(self,rgb,mask,prompt=""):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ValueError("未安装 ONNX Runtime；请安装 requirements-lama.txt。") from exc
        with self.lock:
            if self._session is None:
                opts=ort.SessionOptions(); opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
                self._session=ort.InferenceSession(str(self.weights),sess_options=opts,providers=["CPUExecutionProvider"])
            h,w=mask.shape
            ratio=min(1.0,512/max(h,w)); nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
            img=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA) if ratio<1 else rgb
            m=cv2.resize(mask.astype(np.uint8),(nw,nh),interpolation=cv2.INTER_NEAREST)
            if not m.any():
                raise ValueError("选区缩小后过细，可以收紧范围或改用快速修补。")
            img=cv2.copyMakeBorder(img,0,512-nh,0,512-nw,cv2.BORDER_REFLECT_101)
            m=cv2.copyMakeBorder(m,0,512-nh,0,512-nw,cv2.BORDER_CONSTANT,value=0)
            inputs={"image":np.ascontiguousarray(img.transpose(2,0,1)[None],dtype=np.float32)/255.0,
                    "mask":np.ascontiguousarray(m[None,None],dtype=np.float32)}
            y=self._session.run(["output"],inputs)[0]
            if y.shape!=(1,3,512,512) or not np.isfinite(y).all():
                raise ValueError("LaMa 返回的张量尺寸或数值不正确。")
            y=np.rint(np.clip(y[0,:,:nh,:nw].transpose(1,2,0),0,255)).astype(np.uint8)
            return cv2.resize(y,(w,h),interpolation=cv2.INTER_CUBIC) if (w,h)!=(nw,nh) else y


def render_graph(config, image, mask, prompt, seed=None):
    cfg=config["generation"]
    params={"$image":image,"$mask":mask,"$prompt":prompt or cfg["default_prompt"],
            "$negative":cfg["negative"],"$checkpoint":cfg["checkpoint"],"$seed":secrets.randbits(48) if seed is None else seed,
            "$steps":cfg["steps"],"$cfg":cfg["cfg"],"$prefix":"zhengdao_result"}
    with (ROOT/"workflows"/"sdxl-inpaint.api.json").open(encoding="utf-8") as f:
        graph=json.load(f)
    for v in graph.values():
        v["inputs"]={k:params.get(x,x) if isinstance(x,str) else x for k,x in v["inputs"].items()}
    names=cfg.get("loras",[])
    model,clip=["1",0],["1",1]
    for index, lora in enumerate(names,40):
        nid=str(index)
        graph[nid]={"class_type":"LoraLoader","inputs":{"model":model,"clip":clip,"lora_name":lora["name"],
                    "strength_model":lora.get("model",0.7),"strength_clip":lora.get("clip",0.7)}}
        model,clip=[nid,0],[nid,1]
    graph["4"]["inputs"]["clip"]=clip;graph["5"]["inputs"]["clip"]=clip;graph["8"]["inputs"]["model"]=model
    return graph


class Comfy:
    def __init__(self,base,config):
        self.base=endpoint(base); self.config=config

    def upload(self,raw):
        name="zhengdao_"+secrets.token_hex(12)+".png"
        boundary="----zd"+secrets.token_hex(16)
        prefix=f'--{boundary}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput\r\n--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n'.encode()
        answer=json.loads(fetch(self.base,"/upload/image",prefix+raw+f'\r\n--{boundary}--\r\n'.encode(),"multipart/form-data; boundary="+boundary))
        filename=answer.get("name"); folder=answer.get("subfolder","")
        if not filename or Path(filename).name!=filename or (folder and (folder.startswith("/") or ".." in folder.split("/"))):
            raise ValueError("推理服务未返回受支持的上传标识。")
        return folder+"/"+filename if folder else filename

    def generate(self,rgb,mask,prompt):
        cfg=self.config["generation"]; h,w=mask.shape
        factor=min(1.0,int(cfg["max_side"])/max(h,w))
        iw,ih=max(1,round(w*factor)),max(1,round(h*factor))
        image=cv2.resize(rgb,(iw,ih),interpolation=cv2.INTER_AREA) if factor<1 else rgb
        m=cv2.resize(mask.astype(np.uint8)*255,(iw,ih),interpolation=cv2.INTER_NEAREST)
        if not m.any():
            raise ValueError("选区缩小后不可见，请改为更小的裁剪区域。")
        pw=max(64,(iw+7)//8*8); ph=max(64,(ih+7)//8*8)
        image=cv2.copyMakeBorder(image,0,ph-ih,0,pw-iw,cv2.BORDER_REPLICATE)
        m=cv2.copyMakeBorder(m,0,ph-ih,0,pw-iw,cv2.BORDER_REPLICATE)
        a,b=self.upload(png(image)),self.upload(png(m))
        submit=getjson(self.base,"/prompt",{"prompt":render_graph(self.config,a,b,prompt),"client_id":secrets.token_hex(16)})
        job=submit.get("prompt_id")
        if not isinstance(job,str) or not job:
            raise ValueError("ComfyUI 没有接收工作流。")
        due=time.monotonic()+int(cfg["timeout_s"])
        while time.monotonic()<due:
            info=getjson(self.base,"/history/"+urllib.parse.quote(job,safe=""),timeout=10).get(job)
            if info:
                status=info.get("status",{}).get("status_str")
                if status in {"error","failed"}:
                    raise ValueError("ComfyUI 推理失败，请检查模型规格、显存或服务日志。")
                images=info.get("outputs",{}).get("10",{}).get("images",[])
                if images:
                    part={k:images[0][k] for k in ("filename","subfolder","type") if k in images[0]}
                    raw=fetch(self.base,"/view?"+urllib.parse.urlencode(part))
                    with Image.open(io.BytesIO(raw)) as im:
                        if im.size!=(pw,ph):
                            raise ValueError("生成模型输出尺寸不符合工作流约定。")
                        out=np.array(im.convert("RGB"))[:ih,:iw]
                    return cv2.resize(out,(w,h),interpolation=cv2.INTER_CUBIC) if (iw,ih)!=(w,h) else out
                if status=="success":
                    raise ValueError("生成任务没有返回图片。")
            time.sleep(.5)
        raise ValueError("生成超时。ComfyUI 队列可能仍有此任务；可在其界面取消。")


class Vision:
    def __init__(self,base,model):
        self.base=endpoint(base); self.model=model

    def describe(self,frame,text):
        im=Image.fromarray(frame.rgb); im.thumbnail((896,896)); out=io.BytesIO()
        im.save(out,format="JPEG",quality=85)
        payload={"model":self.model,"stream":False,"messages":[{"role":"system",
                 "content":"你是摄影修图助手。用中文说明图中内容、用户要求改哪里和应保留什么。不要声称已经编辑。不要输出工具调用。"},
                 {"role":"user","content":text,"images":[base64.b64encode(out.getvalue()).decode()]}]}
        result=getjson(self.base,"/api/chat",payload,timeout=90)
        reply=result.get("message",{}).get("content")
        if not isinstance(reply,str) or not reply.strip():
            raise ValueError("视觉模型未返回文字。")
        return reply[:4000]
