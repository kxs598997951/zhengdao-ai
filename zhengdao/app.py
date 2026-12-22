"""Optional file-based command line editor; no browser server."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from PIL import Image

from .core import encode, load_image, load_mask, perform
from .engines import Comfy, Lama, Vision
from .deployment import vision_paths
from .local_engines import LocalDiffusion, ManagedVision, SD_SAFETENSORS

ROOT=Path(__file__).resolve().parent.parent
def config(path):
    with open(path,encoding="utf-8") as f:
        cfg=json.load(f)
    c=cfg["generation"]
    if not (128<=c["max_side"]<=2048 and 1<=c["steps"]<=80 and 10<=c["timeout_s"]<=900 and c["checkpoint"]):
        raise ValueError("生成配置的分辨率、步数、超时或模型名称无效。")
    if len(c.get("loras",[]))>4:
        raise ValueError("最多挂载 4 个 LoRA。")
    return cfg


def file_arg(value):
    return Path(value).read_bytes()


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
    edit=subs.add_parser("edit",help="接收外部编辑器导出的原图和蒙版")
    edit.add_argument("--input",required=True);edit.add_argument("--mask");edit.add_argument("--output",required=True)
    edit.add_argument("--mode",choices=["remove","lama","clone","fill","extend-edge","outpaint"],required=True)
    edit.add_argument("--offset",type=int,nargs=2);edit.add_argument("--padding",type=int,nargs=4,metavar=("左","上","右","下"))
    edit.add_argument("--match",action="store_true");edit.add_argument("--feather",type=int,default=0)
    edit.add_argument("--prompt",default="")
    for sub in (edit,):
        sub.add_argument("--config",default=str(ROOT/"config.example.json"))
        sub.add_argument("--models",default=str(ROOT/"models"),help="整合模型目录")
        sub.add_argument("--local-diffusion",help="加载已有的同结构本地 SD1.5 inpainting 权重")
        sub.add_argument("--lama",help="本地、可信的 LaMa ONNX 文件")
        sub.add_argument("--comfy",help="显式指定本机或受信局域网 ComfyUI")
    args=parser.parse_args(argv)
    try:
        lama,comfy,diffusion,vision=setup(args)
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

