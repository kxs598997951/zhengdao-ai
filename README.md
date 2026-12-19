# 正道的光 AI · V0.1

本地摄影修图工作台：打开照片，标出要改的范围，做局部修补或消除，再以原尺寸导出。不会训练模型，不包含人像美化。

## 先在 Mac 跑起来

需要原生 ARM64 Python 3.11 或更新版本。第一次安装依赖需联网；安装好以后，基础编辑不需要联网。

```bash
git clone https://github.com/kxs598997951/zhengdao-ai.git
cd zhengdao-ai
sh scripts/start-mac.sh
```

页面只监听 `127.0.0.1:8765`。若浏览器未打开，手动访问该地址。上传按钮是把照片读进**本机工作台**，不是上传到互联网。页面上先选图，用画笔涂遮罩或框选主体，选「快速修补」，点「应用编辑」与「下载结果」。

启用用过真实模型验证的 LaMa 消除：

```bash
# 先在仓库目录建好 .venv；若基础服务还在运行，先在其终端按 Ctrl+C
.venv/bin/python -m pip install -r requirements-lama.txt
.venv/bin/python scripts/download-lama.py
sh scripts/start-mac.sh --lama models/lama_fp32.onnx
```

下载的是约 199 MiB 的固定版本权重，脚本核对 SHA-256。不要把模型或客户原片提交到 GitHub。Windows 可执行 `powershell -ExecutionPolicy Bypass -File scripts/start-windows.ps1`，Linux 可用同一 shell 脚本；均尚未在目标设备实测。也可以手动执行 `python -m zhengdao.app serve`。

## 能验证到哪一步

| 功能 | 验证状态 |
| --- | --- |
| 框选主体、画笔、擦除、归位前后对比 | Chromium 实测框选和对比入口；GrabCut 不是 SAM 2 |
| 快速修补、仿制图章 | 算法、导出验证；图章取样从原图读取 |
| LaMa 去物与修复 | 真正加载 ONNX 权重，在 Linux CPU 及浏览器链路实测 |
| 原尺寸母版 | 6048×4032 PNG 同尺寸，授权遮罩外逐像素零变化 |
| 扩图 | 边缘占位可用；原图矩形原样保留。SDXL 生成扩图仅做接口及回贴测试 |
| 中文指令 | 本地规则推荐操作；不执行、不扩大遮罩。Qwen3-VL 图像理解仅做接口测试 |
| 色彩自适应 | 根据遮罩附近上下文做有幅度上限的局部 RGB 匹配；不是整图风格生成 |
| SDXL、LoRA | 工作流、API 测试替身及节点接线已验证；未用真实 SDXL/LoRA 权重推理 |
| Krita / AI Diffusion、SAM 2、FLUX.2 Klein | Krita 有文件式接入步骤，未点击实测；其他是候选，不列为已部署 |

**PNG 母版与 JPG 副本不是同一个保证。** PNG 对解码并按 EXIF 旋正后的 8 位 RGB 像素做保护；JPG 保持尺寸、最高质量及 4:4:4，但重新编码可能改动非编辑区。选 PNG 如需严格保证人物、五官或衣料不变；把这些留在遮罩之外。RAW、16 位、透明原图暂不支持；先在摄影软件导出 8 位 RGB。原图不被覆盖，不保留 EXIF、GPS 等元数据；支持的 RGB ICC 会写入输出。V0.1 不声称跨色域模型贴图完全色彩管理。

- [部署与 Krita / ComfyUI 接入](docs/DEPLOY.md)
- [架构、模型选择、下一阶段](docs/ARCHITECTURE.md)
- [实测结果与复现](docs/VERIFICATION.md)
