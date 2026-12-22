"""Dedicated local quality mode. No use of configured external endpoints."""
import sys
from pathlib import Path

from .core import encode, load_image, load_mask
from .hardware import probe_isolated, schedule
from .local_engines import ManagedVision
from .personal import Personal
from .quality import Editor
from .xl import XL, XL_FILES
from .deployment import active, vision_paths, VISION


class Studio:
    def __init__(self, models, data_dir, adapter=None, adapter_mode=None, predictor=None, vision_worker=None, vision_mode=None, model_versions=None):
        self.personal = Personal(data_dir)
        models = Path(models)
        binary = models/"runtime"/("llama-server.exe" if sys.platform == "win32" else "llama-server")
        gen = models/"sdxl"
        self.profile = active(models)
        vision = vision_paths(models) if vision_worker is None else ()
        self.vision_mode = vision_mode or ('experimental_peft' if vision_worker is not None else 'base_gguf')
        self.model_versions = model_versions or {}
        required = [binary, *vision] if vision_worker is None else []
        self.editor = None
        self.adapter = adapter
        self.adapter_mode = adapter_mode or ('experimental' if adapter else 'base')
        if adapter and not (Path(adapter)/"pytorch_lora_weights.safetensors").is_file():
            raise ValueError("未找到指定的 LoRA 适配器。")
        if self.profile["sdxl"] and all(x.is_file() for x in [*required, *(gen/name for name in XL_FILES)]):
            self.editor = Editor(vision_worker if vision_worker is not None else ManagedVision(binary, *vision), XL(gen, adapter), predictor=predictor)

    def status(self):
        state = {"ready": False, "lora": bool(self.adapter), "adapter_mode": self.adapter_mode, "vision_mode": self.vision_mode, "model_versions": self.model_versions}
        if not self.editor:
            return dict(state, message="本次部署未启用 SDXL 或模型不完整；基础编辑仍可使用。")
        try:
            resources = probe_isolated()
            state["hardware"] = resources.status()
            state.update(policy=schedule(resources), ready=True)
        except (ImportError, ValueError, RuntimeError, OSError, __import__("subprocess").SubprocessError) as exc:
            state["message"] = str(exc)
        return state

    def handle(self, handler, req, decode):
        store, path = self.personal, handler.path
        if path == "/api/reference":
            count = store.add(load_image(decode(req["image"])))
            return handler.data({"count": count})
        if path == "/api/accept":
            if req.get("consent") is not True:
                raise ValueError("请先确认同意保存该样本。")
            store.accept(req["ticket"])
            return handler.data({"saved": True})
        if path == "/api/render":
            item = store.get(req["ticket"])
            fmt = req.get("format", "png")
            return handler.send(200, encode(item.result, fmt), "image/png" if fmt == "png" else "image/jpeg")
        if not self.editor:
            raise ValueError("本次部署未启用 SDXL 或视觉模型不完整。")
        store.forget()
        if handler.server.diffusion:
            handler.server.diffusion.release()
        if handler.server.lama:
            handler.server.lama.release()
        frame = load_image(decode(req["image"]))
        mask = None
        if req.get("padding") is None and req.get("mask"):
            mask = load_mask(decode(req["mask"]), frame.rgb.shape[1::-1], resize=req.get("preview_mask") is True)
        elif req.get("padding") is not None and req.get("mask"):
            raise ValueError("扩图与局部遮罩不能同时提交。")
        elif req.get("padding") is None and req.get("auto_locate") is not True:
            raise ValueError("请标记选区或明确启用自动定位。")
        status = self.status()
        if not status["ready"]:
            raise ValueError(status["message"])
        ref = store.nearest(frame) if req.get("personal") is True else None
        outcome = self.editor.run(frame, req["prompt"], mask, padding=req.get("padding"), reference=ref,
                                  feather=req.get("feather", 0), match=req.get("match") is True)
        outcome.report.update(hardware=status["hardware"], lora=bool(self.adapter), adapter_mode=self.adapter_mode,
                              model="SDXL inpainting 0.1", vision_mode=self.vision_mode, model_versions=self.model_versions, vision=("Qwen3-VL PEFT "+self.vision_mode if self.vision_mode != "base_gguf" else f"Qwen3-VL-{VISION[self.profile['vision']]} Q4_K_M"))
        return handler.data({"ticket": store.remember(outcome), "report": outcome.report})

