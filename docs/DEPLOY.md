# 部署一套工具，不拼模型界面

## 统一启动（V0.1.2）

从默认 `main` 分支下载 ZIP 并完整解压。Windows x64 双击根目录「启动正道的光AI.cmd」，Apple Silicon 双击「启动正道的光AI.command」。Linux x64 执行 `bash scripts/start-mac.sh`。旧的独立高质量脚本已移除，原命令行的 Quality / Full 参数兼容但不再决定安装范围。

首次启动按顺序进行：

1. 使用固定版本并校验 SHA-256 的 [uv 0.9.18](https://github.com/astral-sh/uv/releases/tag/0.9.18) 在项目内准备 Python 3.12 和虚拟环境。兼容的原有 .venv 直接复用，不兼容的目录会备份，不覆盖系统 Python。
2. 探测 NVIDIA 设备、Apple Silicon 或 CPU，选择相应的 PyTorch 2.8.0 构建，安装统一推理、训练依赖，检查导入、pip 依赖与实际张量运算。NVIDIA 系统驱动须兼容 CUDA 12.8，不自动安装或更换系统驱动。
3. 下载两份固定模型清单的全部资源、llama.cpp 本地运行时，以及 [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) 原始训练 Safetensors。训练模型文件摘要由固定 Git 提交的供应商文件元数据取得并缓存，LFS 权重校验 SHA-256，小型 Git 文件校验 Git blob ID。
4. 校验资源后在浏览器打开 `http://127.0.0.1:8765/`，仅监听本机。已验证资源可离线复用。不会上传照片或自动开始训练。

基础和高质量模型约 16 GiB，原始 Qwen 训练模型再约 16.3 GiB，加上 Python、CUDA 依赖及缓存，建议至少 50 GiB 空闲空间；后续素材与训练输出另计。若需要重跑，直接双击相同入口，支持 Range 的下载会保留 .part 继续，完成文件校验摘要后原子替换。网关不支持 Range 时该文件从头重新下载。首次启动需要访问 GitHub、PyPI、PyTorch 官方下载域及 Hugging Face。

### 故障诊断

- 启动失败不应直接闪退，Windows 保留失败窗口，Mac 保留终端提示，日志在 `logs/startup-windows.log`、`logs/startup-mac.log`、`logs/bootstrap.log`。
- Mac 若因下载的脚本执行权限被系统拒绝，可在终端进入解压目录运行 `bash scripts/start-mac.sh`，不需要关闭系统保护。
- Windows 旧下载的 main 文件可能没有版本记录。确认 README 第一行显示 V0.1.2，解压整个 ZIP，不在压缩包预览内运行。
- 已准备好资源时可从命令行附加 `--offline`（所有缺失/损坏项报错，不联网），或 `--prepare-only`（只安装检查、不启动服务）。Windows 用 `.venv\Scripts\python.exe scripts/bootstrap.py --offline`；Mac 用 `bash scripts/start-mac.sh --offline`。
- 若没有兼容的 NVIDIA GPU/Metal，本机使用 CPU 环境，高质量推理当前仍需 CUDA/MPS，不能把 CPU 安装成功等同于全部功能可运行。资源不足报错，不偷偷换小模型。

此前 Linux CPU + Chromium 的基础功能已做过完整链路实测。V0.1.2 新安装器仅执行了本地下载模拟、启动协调和版本单元测试、Python 编译及 Bash 语法检查；全仓 40 项运行中 25 项通过、1 项跳过、14 项因缺少 torch/cv2 等依赖报错；未实际下载全部权重，未在全新 Windows/Mac 实机完成安装、推理或训练。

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
3. 用 `bash scripts/start-mac.sh --config config.local.json --comfy http://127.0.0.1:8188` 启动，保留同一 UI。该外接后端仅已验接口及工作流，不代替默认引擎的真实验收。

仅允许本机或显式指定的局域网引擎；不要暴露服务到公网。远端 ComfyUI 会在自身 input/output 目录落盘，默认本地引擎不需要向远端发送照片。

## 外部编辑器是可选项

现有 Krita 文件桥依然可用，和用户验收路径分开。高级选区可以另行导出同尺寸、白改黑保的 PNG 蒙版，通过原有 `python -m zhengdao.app edit` 指令批处理，但常规九项功能不依赖这个步骤。Krita AI Diffusion 联动、SAM 2、FLUX 是后续候选，并非本版必备。

