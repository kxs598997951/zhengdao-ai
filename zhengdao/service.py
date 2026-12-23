"""Dedicated local quality mode. No use of configured external endpoints."""
import sys
from pathlib import Path

from .hardware import probe_isolated
from .local_engines import ManagedVision, SD_SAFETENSORS
from .adaptive_edit import AdaptiveEdit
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
        missing = next((x for x in required if not x.is_file()), None)
        self.problem = ""
        if missing:
            self.problem = f"缺少视觉模型文件：{missing.relative_to(models)}"
            return
        xl_problem = self.profile.get("sdxl_problem") or ""
        missing = next((name for name in XL_FILES if not (gen/name).is_file()), None)
        if missing:
            xl_problem = f"缺少模型文件：sdxl/{missing}"
        elif not (self.profile["sdxl"] or self.profile.get("local_sdxl") is True):
            xl_problem = xl_problem or "本次未启用 SDXL"
        # The standard launcher verifies the pinned SD1.5 files before launching.
        sd15 = models/"sd15"
        if not all((sd15/name).is_file() for name in ("model_index.json", *SD_SAFETENSORS)):
            sd15 = None
        if xl_problem and (adapter or not sd15):
            self.problem = xl_problem
            return
        generator = AdaptiveEdit(XL(gen, adapter), sd15, xl_problem)
        worker = vision_worker if vision_worker is not None else ManagedVision(binary, *vision)
        self.editor = Editor(worker, generator, predictor=predictor)

    def require_editor(self, notify=None):
        if self.editor is None:
            raise ValueError(self.problem + " 请释放内存后重启，让启动器检查模型。")
        resources = probe_isolated()
        generator = self.editor.generator
        generator.notify = notify or (lambda message: None)
        policy, reason = generator.select(resources)
        label = "SD1.5" if policy == "sd15" else "SDXL"
        generator.show(f"正在看图，预计使用 {label}" + (f" · {reason}" if reason else ""))
        print(f"高质量编辑：{policy}，可用内存 {resources.free_ram:.2f} GiB，空闲显存 {resources.free_vram} GiB", flush=True)
        return self.editor

    def status(self):
        state = {"ready": False, "lora": bool(self.adapter), "adapter_mode": self.adapter_mode, "vision_mode": self.vision_mode, "model_versions": self.model_versions}
        if not self.editor:
            return dict(state, message=self.problem)
        try:
            resources = probe_isolated()
            state["hardware"] = resources.status()
            state.update(policy=self.editor.generator.select(resources)[0], ready=True)
        except (ImportError, ValueError, RuntimeError, OSError, __import__("subprocess").SubprocessError) as exc:
            state["message"] = str(exc)
        return state
