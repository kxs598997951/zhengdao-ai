"""Dedicated local quality mode. No use of configured external endpoints."""
import sys
from pathlib import Path

from .hardware import probe_isolated
from .local_engines import ManagedVision
from .personal import Personal
from .quality import Editor
from .xl import XL, XL_FILES, edit_policy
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
        missing = next((x for x in [*required, *(gen/name for name in XL_FILES)] if not x.is_file()), None)
        self.problem = self.profile.get("sdxl_problem") or ""
        if missing:
            self.problem = f"缺少模型文件：{missing.relative_to(models)}"
        elif not (self.profile["sdxl"] or self.profile.get("local_sdxl") is True):
            self.problem = self.problem or "本次未启用 SDXL，请检查 CUDA 或 Metal。"
        if not self.problem:
            self.editor = Editor(vision_worker if vision_worker is not None else ManagedVision(binary, *vision), XL(gen, adapter), predictor=predictor)

    def require_editor(self):
        if self.editor is None:
            raise ValueError(self.problem + " 请释放内存后重启，让启动器检查模型。")
        resources = probe_isolated()
        policy = edit_policy(resources, self.adapter)
        print(f"高质量编辑：{policy}，可用内存 {resources.free_ram:.2f} GiB，空闲显存 {resources.free_vram} GiB", flush=True)
        return self.editor

    def status(self):
        state = {"ready": False, "lora": bool(self.adapter), "adapter_mode": self.adapter_mode, "vision_mode": self.vision_mode, "model_versions": self.model_versions}
        if not self.editor:
            return dict(state, message=self.problem)
        try:
            resources = probe_isolated()
            state["hardware"] = resources.status()
            state.update(policy=edit_policy(resources, self.adapter), ready=True)
        except (ImportError, ValueError, RuntimeError, OSError, __import__("subprocess").SubprocessError) as exc:
            state["message"] = str(exc)
        return state
