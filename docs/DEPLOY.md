> 当前交付架构为原生 Tkinter 客户端；历史浏览器测试记录仅作研发追溯，不再属于现行验收范围。

# 部署一套工具，不拼模型界面

## 统一启动（阶段11研发测试版）

阶段11测试使用经核验的 feature/learning-core 增量测试包；正式交付分支尚未创建。新装可下载对应研发提交的完整源码。Windows x64 双击根目录「启动正道的光AI.cmd」，Apple Silicon 双击「启动正道的光AI.command」。Linux x64 执行 `bash scripts/start-mac.sh`。旧的独立高质量脚本已移除，原命令行的 Quality / Full 参数兼容但不再决定安装范围。

首次启动按顺序进行：

1. 首先检查项目 .venv、系统 PATH、Windows Python 注册表及已安装 Python 管理器、常见 Mac Python 路径和已有 uv 管理的解释器。逐一输出实际版本、位置和兼容结论。标准 64 位 CPython 3.12/3.13 可复用；不直接使用 Python 3.15 或 free-threaded 构建。兼容的现有 .venv 原样保留；使用系统解释器新建 venv 时开启 system-site-packages 以复用兼容的已安装库，安装其他库只修改项目 venv。先尝试 ensurepip 补齐本地缺失的 pip；确实不兼容的旧 venv 会备份。没有兼容 Python 时，优先复用已安装 uv；只有缺少可用 uv 才从已校验的 [uv 0.9.18](https://github.com/astral-sh/uv/releases/tag/0.9.18) 准备独立 Python 3.12。
2. 探测 NVIDIA 设备、Apple Silicon 或 CPU；检查实际安装的项目依赖及其传递依赖版本，而非仅判断旧安装标记。兼容的 PyTorch 2.8 至 3.0 之前版本及 GPU 构建可复用；CUDA 机器装的是 CPU 构建时才补齐官方 CUDA 12.8 对应的 PyTorch 2.8.0 包。只调用 pip 补齐缺失/冲突，使用二进制 wheel，不无差别重装。运行实际导入与张量检查，运行异常报告原因，不自动替换系统驱动。
3. 先校验本地已有模型，缺失或损坏才下载两份固定推理清单及 llama.cpp。硬件自检按实际资源选择 2B、4B 或 8B 视觉推理资产，并判断是否准备 SDXL。常用的 4B 资产为 [Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266)。默认不额外下载原始训练权重，不删除旧模型、8B 断点或旧训练清单。4B 原始训练权重的独立清单见 vision-training.lock.json；LFS 权重校验 SHA-256，小型 Git 文件校验 Git blob ID。
4. 校验资源后直接启动 `python -m zhengdao.desktop` 原生客户端。已验证资源可离线复用。不会上传照片或自动开始训练。

基础和高质量模型约 11.96 GiB，其中 4B 量化版约 2.75 GiB；可选 4B 原始训练模型约 8.28 GiB，加上 Python、CUDA 依赖及缓存，全新安装建议至少 50 GiB 空闲空间；已有合格资源直接复用，后续素材与训练输出另计。若需要重跑，直接双击相同入口，支持 Range 的下载会保留 .part 继续，完成文件校验摘要后原子替换。网关不支持 Range 时该文件从头重新下载。首次启动需要能访问所需资源的一种有效下载源。V0.1.5 下载队列与进度：

- 模型：逐个下载。HF-Mirror（公开文件，不发送 Hugging Face 登录令牌）保留原访问地址，另外尝试无查询参数 resolve、文本配置 raw 地址和官方源，且只将大小及 SHA-256 都与原清单相符的魔搭 ModelScope 文件加入候选。镜像或魔搭提供的数据不能改变原固定版本或精度。在所有续传候选无法继续时，才允许从已知可连接但不支持 Range 的源重下单个文件。
- 单个文件在有限候选/重试后仍失败，写入 `models/.download-queue.json`，继续其余模型和运行时；首轮结束集中再补齐。下一次启动优先失败/中断文件；实际成功以原清单完整性校验为准，队列状态不替代校验。连接超时/拒绝后短暂冷却该主机，避免全部文件重复长时间等待；403/404 仅针对具体 URL。最终仍缺资源时输出清晰列表并保留断点，完整工作台不会被错误标记为就绪。
- 内置 `scripts/seed-configs.json` 的 12 份唯一摘要配置覆盖 13 个清单文件（不含模型或 tokenizer 大文件）：仅原固定 SHA-256 和大小完全匹配时用于离线补齐，包括 SD 1.5 VAE 的 552 字节配置。配置来自两份原固定模型清单列明的官方 Hugging Face 仓库，仅记录机器可读的参数，不重新分发模型权重。可选训练原始权重使用随源码附带的官方固定提交清单，GitHub 运行时也可能必须访问官方。
- 环境：清华 PyPI 镜像与官方源分别尝试，CUDA wheel 可尝试阿里云对应的精确版本，失败回到 PyTorch 官方；uv/Python 通过中科大镜像或原发布源重试。进度基于实际字节或下载工具原生终端显示，不需要打开流量监视器。pip/uv 的中断续传能力取决于其版本和下载源，不能承诺旧 pip 对未完成 wheel 续传。
- 进度条每约 2 秒更新（连接/读取等待、校验期间显示当前阶段），文件大小、速度、ETA 和分阶段总量按实际下载数据估算。镜像直连尽量避免显式 HTTP 代理，但系统 VPN/TUN 仍可能接管流量；镜像存量和可达性因网络而异，不能保证免代理。若只允许官方源，可通过进程环境变量 `ZHENGDAO_OFFICIAL_ONLY=1` 禁用镜像。
- 临时文件和新增 pip/HF/Torch/uv 缓存位于项目 `.bootstrap/temp`、`.bootstrap/cache`、`.bootstrap/uv-cache`，不迁移或删除旧 C 盘缓存、不更改系统全局环境变量。请将项目放在容量充足的非系统盘，原系统 Python 保留原安装位置。

### 故障诊断

- 启动失败不应直接闪退，Windows 保留失败窗口，Mac 保留终端提示，日志在 `logs/startup-windows.log`、`logs/startup-mac.log`、`logs/bootstrap.log`。
- Mac 若因下载的脚本执行权限被系统拒绝，可在终端进入解压目录运行 `bash scripts/start-mac.sh`，不需要关闭系统保护。
- Windows 旧下载的 main 文件可能没有版本记录。确认 zhengdao/__init__.py 显示测试包对应版本，解压整个 ZIP，不在压缩包预览内运行。
- 更新源码时覆盖旧目录中的源码，保留 .venv、.bootstrap、models 和本地素材；避免每次新建目录或删除旧环境。
- 已准备好资源时可从命令行附加 `--offline`（所有缺失/损坏项报错，不联网），或 `--prepare-only`（只安装检查、不启动服务）。Windows 用 `.venv\Scripts\python.exe scripts/bootstrap.py --offline`；Mac 用 `bash scripts/start-mac.sh --offline`。
- 若没有兼容的 NVIDIA GPU/Metal，本机使用 CPU 环境，高质量推理当前仍需 CUDA/MPS，不能把 CPU 安装成功等同于全部功能可运行。资源不足报错，不偷偷换小模型。

V0.1.5 新增队列、精确小配置离线恢复、403 备用地址、国内候选 SHA 筛选等回归测试。用户在 V0.1.4 已通过 HF-Mirror 完成 SD 1.5 UNet 断点续传并校验，随后 552 字节 VAE 配置的 403 导致卡住；本版已离线验证该文件恢复，真实国内网络完整下载仍待实机确认。

V0.1.4 新增本地 HTTP 模拟断网、换源续传、失败保留、源选择及缓存目录测试；镜像真实可达性、Windows/macOS 原生进度、完整模型实机仍待验证。用户使用 V0.1.3 的 RTX 3060 Laptop GPU 已通过 Python 3.13.2、CUDA 版本和实际张量检查，随后在模型下载阶段出现网络超时。

此前 Linux CPU + Chromium 的基础功能已做过完整链路实测。V0.1.3 回归测试覆盖本地 Python 3.12/3.13 兼容判断、依赖实际版本检查、已有 PyTorch 不重复安装、缺失依赖按需安装、离线不联网及已校验运行时复用；另以真实 Linux Python 3.12 在离线模式创建虚拟环境并运行测试入口。尚未在 Windows PowerShell、macOS 或用户的 RTX 3060 实机完整验证；完整模型下载及 GPU 训练仍待验收。

## 资源来源

| 资源 | 用途 |
|---|---|
| [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | 局部填充与扩画布；CreativeML Open RAIL-M，沿用原模型安全检查器 |
| [Qwen3-VL-4B Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) + [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13509) | 中文看图与生成提示；运行包只开随机本机端口，使用临时密钥，使用后退出 |
| [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) | 真实去物与修复，固定 FP32 权重 |

具体版本、文件及摘要见 `models.lock.json` 和 `scripts/prepare-full.py`。使用和再分发遵循来源各自许可证。仓库只保存启动脚本、适配器、配置和校验摘要；不分发模型权重、原图、推理日志或用户输出。

## 可选高性能后端

无需这一步也能用默认工具。已有授权的 ComfyUI 时，可通过可选文件 CLI，可把生成工作交给较高性能的 Windows/Linux 设备。

1. 按 [ComfyUI 官方工程](https://github.com/Comfy-Org/ComfyUI) 安装，将兼容的 SDXL inpaint 单文件权重放入 `models/checkpoints/`。
2. 在本项目 `config.local.json` 里设置 `generation.checkpoint`。匹配 SDXL 架构的 LoRA 可加到 `generation.loras`，每项例如 `{"name":"photo.safetensors","model":0.6,"clip":0.6}`。FLUX 不复用同一工作流。
3. 外接 ComfyUI 仅保留可选文件命令行接口，不是原生客户端启动参数。

仅允许本机或显式指定的局域网引擎；不要暴露服务到公网。远端 ComfyUI 会在自身 input/output 目录落盘，默认本地引擎不需要向远端发送照片。

## 外部编辑器是可选项

现有 Krita 文件桥依然可用，和用户验收路径分开。高级选区可以另行导出同尺寸、白改黑保的 PNG 蒙版，通过原有 `python -m zhengdao.app edit` 指令批处理，但常规九项功能不依赖这个步骤。Krita AI Diffusion 联动、SAM 2、FLUX 是后续候选，并非本版必备。


## 阶段11 Windows 实机准备（待最终测试包）

关闭旧客户端和训练任务。备份源码及个人数据，保留原项目目录的 `.venv`、`.bootstrap`、`models`、下载断点、日志及学习数据。只按最终增量包清单更新源码，禁止镜像式删除整个目录。进入原项目目录后，在 PowerShell 执行：

```powershell
& .\.venv\Scripts\python.exe scripts/bootstrap.py --training-assets --prepare-only
& .\.venv\Scripts\python.exe scripts/bootstrap.py --training-assets --offline
```

第一条联网按需准备依赖和训练资产，第二条验证资源后离线启动原生客户端。若原虚拟环境不可用，先使用根目录统一启动入口修复。资源自检若未选 SDXL，不能认为生成训练资产已齐备；释放内存/显存后重试并核对日志。不要因训练需要而删除旧模型或重装兼容环境。RTX 3060 Laptop 6 GiB / 16 GiB 的真实训练仍待验收；自动资源选择及模拟调度不代表训练成功。
