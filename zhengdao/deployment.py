"""Conservative deployment estimates, not proof of successful inference."""
import json
from pathlib import Path

VISION = {"qwen": "2B", "qwen4": "4B", "qwen8": "8B"}


def choose(r):
    # Current llama.cpp package runs vision on CPU (-ngl 0).
    total, free = r["total_ram"], r["free_ram"]
    if total >= 24 and free >= 13:
        vision = "qwen8"
    elif total >= 12 and free >= 7.5:
        vision = "qwen4"
    elif free >= 4.5:
        vision = "qwen"
    else:
        raise ValueError("当前可用内存不足 4.5 GiB，暂停模型下载；请释放资源后重试。")
    xl = ((r["device"] == "cuda" and total >= 15 and free >= 8.5
           and (r.get("free_vram") or 0) >= 2.5)
          or (r["device"] == "mps" and free >= 11))
    return {"vision": vision, "sdxl": xl, "hardware": r, "verified": False}


def active(models):
    path = Path(models)/".deployment.json"
    if not path.is_file():
        return {"vision": "qwen4", "sdxl": True, "verified": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("vision") not in VISION or type(data.get("sdxl")) is not bool:
        raise ValueError("部署配置无效，请重新启动自检。")
    return data


def vision_paths(models):
    group = active(models)["vision"]
    name = "Qwen3VL-" + VISION[group] + "-Instruct"
    root = Path(models)/group
    return root/(name+"-Q4_K_M.gguf"), root/("mmproj-"+name+"-Q8_0.gguf")
