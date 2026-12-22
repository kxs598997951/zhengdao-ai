"""Dedicated local quality mode. No use of configured external endpoints."""
import sys
from pathlib import Path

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
