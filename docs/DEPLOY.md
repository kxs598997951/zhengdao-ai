# 本地部署与模型接入

## 1. Mac、Windows 和 Linux

- MacBook Air M2：先跑基础编辑和 CPU LaMa。用 ARM64 Python 创建独立虚拟环境；不默认下载 Torch 或扩散模型。不以云 Linux 的耗时推断 M2 速度。
- Windows RTX 5070（待确认）或有 GPU 的 Linux：作为可选 ComfyUI 推理主机。请先确认 GPU 显存、驱动和 PyTorch/CUDA 组合；16 GB 是所报系统内存，不是 VRAM。第一轮生成只测裁剪区、单图。基础工作台本身不要求 GPU。
- 高性能端如果是公司设备，只在有权使用且项目素材允许的情况下配置。默认不发送照片到该设备。

手动设置：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m zhengdao.app serve --open
```

Windows 对应解释器为 `.venv\Scripts\python.exe`。首次安装包和权重时需要网络；之后基础模式和 LaMa 可离线运行。系统只保留当前页面和请求内存中的照片；关闭或刷新网页须重新载图。浏览器下载文件由用户保存。

## 2. 可选 ComfyUI / SDXL / LoRA（真实权重仍待验证）

1. 按 [ComfyUI 官方工程](https://github.com/Comfy-Org/ComfyUI) 安装并启动。客户端使用 [官方 API 示例](https://github.com/Comfy-Org/ComfyUI/tree/master/script_examples) 同类接口。
2. 在 ComfyUI 的 `models/checkpoints/` 放入你已验证能被 `CheckpointLoaderSimple` 加载的 SDXL inpaint 单文件权重。若下载的是 [Hugging Face SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) 的 Diffusers 目录格式，不能只把它改名成单文件；当前工作流需要兼容的 checkpoint，本工程不随包提供转换或权重。
3. 复制 `config.example.json` 至 `config.local.json`，把 `generation.checkpoint` 改为实际权重文件名。把自有兼容 LoRA 放到 ComfyUI 的 `models/loras/`，例如在配置写 `"loras": [{"name":"photo.safetensors","model":0.6,"clip":0.6}]`。同一 SDXL 架构的自定义 checkpoint 或训练成果未来沿用这个入口。FLUX.2 不能套用该 SDXL 图。
4. 启动 `sh scripts/start-mac.sh --config config.local.json --comfy http://127.0.0.1:8188`。选「生成式填充」，涂出范围；扩图则在「生成式扩图」填四边的增量。扩图从原图之外生成，原图不重绘，拼接处仍要看片。若真实模型对中文提示不稳定，先用简短英文提示。

引擎地址只接受本机或显式配置的私网 IP，不使用 HTTP 代理，不跟随跳转。首选通过已授权的私有通道访问 Windows/Linux 上的服务，不把应用或 ComfyUI 暴露到公网。ComfyUI 默认会在自己的 input/output 目录保存所传裁剪图、遮罩和结果；使用 LAN 引擎前须确认数据存储权限及清理策略。V0.1 不替用户清理远端文件。

## 3. 可选 Qwen3-VL（模型实机待测）

已安装 [Ollama](https://ollama.com/library/qwen3-vl) 的本机可以自行下载 `ollama pull qwen3-vl:2b`，启动工作台时加 `--ollama http://127.0.0.1:11434`。只有点「看图理解」才传一张最长边 896 像素的预览给你配置的服务。回复仅作建议，不自动涂遮罩或执行编辑。仅点「解析指令」不需要模型。

## 4. 与 Krita 协作

先复用 Krita 的图层、仿制图章、选区和 [Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion)，不另写 Krita 插件。可手动走以下文件桥：

1. 在 Krita 留存原图层，导出 8 位 RGB PNG；用同尺寸黑底白区 PNG 表示选区（白色允许编辑）。
2. 用下面命令生成另一份 PNG，原文件不动。
3. 把结果以新图层导入 Krita，与原层同位置叠加；把应用自身的层变换、颜色空间转换及 JPG 有损输出和本工具的像素保护区分开。

```bash
.venv/bin/python -m zhengdao.app edit --input source.png --mask selection.png \
  --mode lama --lama models/lama_fp32.onnx --output result.png
```

快速修补将 `--mode lama --lama ...` 改成 `--mode remove`。扩图传 `--padding 左 上 右 下`。插件若需接到同一台 ComfyUI，使用 [插件自己的 ComfyUI 安装清单](https://github.com/Acly/krita-ai-diffusion/wiki/ComfyUI-Setup)；插件依赖和本工具工作流不是一回事，不能把手工文件桥称为插件实测。
