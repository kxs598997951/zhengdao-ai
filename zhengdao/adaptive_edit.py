"""Select a local inpainting worker. Never re-plan a mask on resource failure."""
import os
from pathlib import Path

import numpy as np

from .hardware import probe_isolated
from .isolated import run_stage
from .xl import edit_policy
from .xl_retry import StageError


def sd15_policy(r):
    # Experimental budgets, rechecked inside the disposable worker.
    if r.device == "cuda" and r.free_ram >= 4.5 and (r.free_vram or 0) >= 2:
        return "cuda"
    if r.device == "mps" and r.free_ram >= 7:
        return "mps"
    if r.device == "cpu" and r.free_ram >= 8:
        return "cpu"
    raise ValueError(f"SD1.5 可用内存 {r.free_ram:.2f} GiB，空闲显存 {r.free_vram or 0:.2f} GiB。"
                     "CUDA 需至少 4.5 / 2 GiB，Metal 需 7 GiB，CPU 需 8 GiB。请释放资源后重试。")


def sd15_resolution(resources):
    """Keep the stronger fallback resolution when measured resources allow it."""
    if ((resources.device == "cuda" and resources.free_ram >= 8 and (resources.free_vram or 0) >= 4.5)
            or (resources.device == "mps" and resources.free_ram >= 12)
            or (resources.device == "cpu" and resources.free_ram >= 16)):
        return 768
    return 512


class AdaptiveEdit:
    enhanced_quality = True
    def __init__(self, xl, sd15, xl_problem=""):
        self.xl = xl
        self.sd15 = sd15
        self.xl_problem = xl_problem
        self.policies = []
        self.notify = lambda message: None

    def select(self, resources, failed=""):
        reason = failed or self.xl_problem
        if not reason:
            try:
                return edit_policy(resources, self.xl.adapter), ""
            except ValueError as exc:
                reason = str(exc).split("。")[0]
        if self.xl.adapter or os.environ.get("ZHENGDAO_EXPERIMENTAL_INT8") == "1":
            raise ValueError(reason + "。指定了 SDXL 适配器或实验模式，未切换模型。")
        if not self.sd15:
            raise ValueError(reason + "。备用 SD1.5 文件不完整，请重启自检。")
        sd15_policy(resources)
        return "sd15", reason

    def show(self, message):
        print(message, flush=True)
        self.notify(message)

    def generate(self, rgb, mask, prompt, negative, seed):
        self.policies = []
        resources = probe_isolated()
        policy, reason = self.select(resources)
        if policy != "sd15":
            self.show("正在生成 · SDXL" + ("（磁盘卸载）" if policy == "disk" else ""))
            try:
                result = self.xl.generate(rgb, mask, prompt, negative, seed, disk_only=policy == "disk")
            except StageError as exc:
                if not exc.resource:
                    raise
                print(str(exc), flush=True)
                resources = probe_isolated()
                policy, reason = self.select(resources, "SDXL 运行资源不足")
            else:
                self.policies = ["SDXL", *self.xl.policies]
                self.show("SDXL 已退出，正在复核结果")
                return result

        self.show(f"切换到 SD1.5 · {reason}")
        size = sd15_resolution(resources)
        def sample(side):
            return run_stage("zhengdao.xl_worker", {
                "mode": "sd15", "path": str(Path(self.sd15).resolve()),
                "prompt": prompt, "negative": negative, "seed": seed, "max_side": side,
            }, {"rgb": rgb, "mask": mask})
        try:
            report, result = sample(size)
        except StageError as exc:
            if not exc.resource or size == 512:
                raise
            self.show("SD1.5 高分辨率资源不足；释放后以 512 档重新生成并复核")
            sd15_policy(probe_isolated())
            report, result = sample(512)
        if result is None or result.shape != rgb.shape or result.dtype != np.uint8:
            raise ValueError("SD1.5 返回了无效图像。")
        self.policies = ["SD1.5", reason, *report["policies"]]
        self.show("SD1.5 已退出，正在复核结果")
        return result
