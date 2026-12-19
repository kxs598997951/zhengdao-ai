# 部署一套工具，不拼模型界面

## 完整模式

Mac 或 Linux：在项目目录执行 `sh scripts/start-mac.sh --full`。Mac 可双击根目录「启动正道的光AI.command」；Windows 可双击「启动正道的光AI.cmd」，或执行 `scripts/start-windows.ps1 -Full`。后者使用 Python 3.12。系统阻止双击脚本时，可在终端按前述方式启动，不应关闭系统保护。

首次准备约 4.2 GiB 模型、运行时，另需 Python 依赖空间。下载使用固定来源和版本、校验文件大小和 SHA-256，不收集或传输照片。下载中断后重新执行同一启动命令，已经校验过的文件会复用。模型已配置时，普通启动会自动加载，不用再次跑完整准备。页面监听 `127.0.0.1:8765`。如没有自动打开，浏览器打开该地址。

Linux CPU + Chromium 已用于完整链路实测。Mac ARM64 和 Windows x64 提供对应启动器及固定 vision 运行包，没有在目标硬件验收。默认本地生成设备按 CUDA、MPS、CPU 探测；如 Apple GPU 兼容性未达到预期，可复制 `config.example.json` 到 `config.local.json`，把 `local_generation.device` 改为 `cpu` 后用 `sh scripts/start-mac.sh --config config.local.json`。CPU 推理可能需要等候，页面不会无提示改成算法占位结果。

## 资源来源

| 资源 | 用途 |
|---|---|
| [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | 局部填充与扩画布；CreativeML Open RAIL-M，沿用原模型安全检查器 |
| [Qwen3-VL-2B Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) + [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13509) | 中文看图与生成提示；运行包只开随机本机端口，使用临时密钥，使用后退出 |
| [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) | 真实去物与修复，固定 FP32 权重 |

具体版本、文件及摘要见 `models.lock.json` 和 `scripts/prepare-full.py`。使用和再分发遵循来源各自许可证。仓库只保存启动脚本、适配器、配置和校验摘要；不分发模型权重、原图、推理日志或用户输出。

## 可选高性能后端

无需这一步也能用默认工具。已有授权的 ComfyUI 时，仍使用同一个页面，可把生成工作交给较高性能的 Windows/Linux 设备。

1. 按 [ComfyUI 官方工程](https://github.com/Comfy-Org/ComfyUI) 安装，将兼容的 SDXL inpaint 单文件权重放入 `models/checkpoints/`。
2. 在本项目 `config.local.json` 里设置 `generation.checkpoint`。匹配 SDXL 架构的 LoRA 可加到 `generation.loras`，每项例如 `{"name":"photo.safetensors","model":0.6,"clip":0.6}`。FLUX 不复用同一工作流。
3. 用 `sh scripts/start-mac.sh --config config.local.json --comfy http://127.0.0.1:8188` 启动，保留同一 UI。该外接后端仅已验接口及工作流，不代替默认引擎的真实验收。

仅允许本机或显式指定的局域网引擎；不要暴露服务到公网。远端 ComfyUI 会在自身 input/output 目录落盘，默认本地引擎不需要向远端发送照片。

## 外部编辑器是可选项

现有 Krita 文件桥依然可用，和用户验收路径分开。高级选区可以另行导出同尺寸、白改黑保的 PNG 蒙版，通过原有 `python -m zhengdao.app edit` 指令批处理，但常规九项功能不依赖这个步骤。Krita AI Diffusion 联动、SAM 2、FLUX 是后续候选，并非本版必备。
