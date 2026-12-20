# 高质量 AI 编辑

本分支新增「高质量 AI 编辑」。原有「应用编辑」保留快速修补、LaMa、SD 1.5、仿制和外接 ComfyUI。高质量按钮只连接本机的 Qwen3-VL 8B 与 SDXL Inpainting。模型缺失、资源不足或加载失败时报告错误，不自动换模型。

## 启动

Windows x64 安装 Python 3.12、支持 CUDA 12.8 的 NVIDIA 驱动。在仓库目录双击「高质量修图.cmd」，或运行以下 PowerShell 命令。

```powershell
.\scripts\start-windows.ps1 -Quality
```

脚本安装 PyTorch 2.8.0 的 cu128 包并实际运行一次 CUDA 张量运算。已有基础模式虚拟环境的，首次使用此入口会更新其中的 PyTorch。请预留约 30 GiB 磁盘空间供下载、缓存和安装。高质量权重新增约 11.85 GiB，连同基础完整模式共约 16.04 GiB，另需运行时和 Python 依赖。首次准备需联网，下载后按固定大小和 SHA-256 校验。中断后可重跑，已通过校验的文件会复用。双击启动器在准备完成后直接离线启动。

Apple Silicon 使用 ARM64 Python 3.12+ 和 `sh scripts/start-mac.sh --quality`。该路径会检查 MPS 张量运算。Metal 路径仍需实机验证。内存不足的 M2 可以手动选用 `--full` 基础模式。已安装后可用 `.venv/bin/python -m zhengdao.app serve --open` 直接启动。Windows 对应解释器为 `.venv\Scripts\python.exe`。

模型清单见 [quality.lock.json](../quality.lock.json)。[Qwen3-VL-8B Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) 使用 Q4_K_M 和 Q8_0 视觉投影，遵循 Apache 2.0。[SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) 使用 FP16 专用九通道权重，使用和分发请遵循模型页的 OpenRAIL++ 许可。保留原有 SD 1.5 检查器。独立 SDXL 管线没有相同的检查器。

## 选择与复核

1. 打开原图，涂出物体、投影、反射等允许修改的部分。也可先框选主体，再用画笔补全。写明要求，例如「去掉石板路上的塑料袋和投影，保留后面行人，接好石板缝」。
2. 点击「高质量 AI 编辑」。局部任务由视觉模型按中文要求判断去物或填充。需要扩图时先选择「生成式扩图」，再填写左、上、右、下的像素数。扩图只改新增区域，不能同时改原图内部。
3. 本机视觉进程查看原图、局部、红色遮罩示意图及可选参考图。规划输出包括保留项、投影判断、英文正向和负向描述。生成器只能提出候选，合成时遮罩外保留源像素。导出前按行块逐像素检查。
4. 同一个视觉模型重新读取原图、遮罩、生成前后局部和生成后全图。目标、阴影和接缝三项均通过、评分至少 80 且确实有变化才算通过。否则换种子并使用复核给出的修订提示再生成一次。两次都失败，明确显示未通过和分数较高的候选。模型评分有误判风险，需人工对照，尤其留意人物、投影、细纹与远景。
5. PNG 保护范围是旋正后 8 位 RGB 解码像素。JPG 有损。局部图按长宽比映射至约百万像素的模型输入，最长边 1344，之后重采样回原图尺寸。大幅扩图不会得到全幅原生分辨率推理。光影分析不会自动扩张用户遮罩，越界的投影需要手工补选。

## 内存策略

本机服务一次只运行一个重任务。高质量任务先释放已有 SD 1.5 和 LaMa 会话，CPU 视觉工作进程每次使用后退出，再运行 SDXL。模型默认不同时驻留。页面显示检测到的硬件，任务开始前和采样前重新读取可用内存及 CUDA 空闲显存。低于 7.5 GiB 可用内存或 2.5 GiB 空闲显存时停止。空闲显存达到 8.5 GiB 时按组件卸载，否则逐层卸载。OOM 后清理并按相同模型、种子、步数和尺寸再试一次，CUDA 重试采用逐层卸载。MPS 按统一内存计算，至少需 10 GiB 可用内存。所有阈值都是初步保护值，实际峰值与图像和驱动相关，无法保证某块显卡必然跑通。

## 照片、认可样本与训练

- 点击添加参考照片才在用户目录 `.zhengdao-ai/style.sqlite` 保存缩略图及色彩、亮度分布、纹理特征。勾选参考库才检索最接近的一张用于看图规划。检索不识别人脸或物品身份。照片没有发给外接服务。
- 服务仅在内存中暂存最近一个高质量结果，30 分钟超时，开始下一次高质量任务也会替换。只有点击「认可并保存为本地训练样本」才在 `.zhengdao-ai/accepted` 写入 source.png、mask.png、target.png 和 edit.json。扩图 source.png 是按边缘复制扩展后的对齐底图。记录包括指令、生成提示、种子、评分、硬件及复核意见。即使导出 JPG，样本仍保存 PNG。只应保存有权训练的照片。文件未加密，请保护本机账户。关闭程序后可手动移除相应样本目录或参考库。
- 数据保存在本机用户目录，可通过 `--personal-dir` 改到其他私有目录。若指定其他目录，编辑器和训练命令应使用一致的路径。请勿将照片、样本、训练输出提交到仓库。

训练是独立的显式操作。先关闭编辑器，由[统一自适应训练调度](ADAPTIVE_TRAINING.md)估算当前资源并选择策略；不再固定要求 10 GiB CUDA 显存。Windows 示例使用新输出目录，已有同名目录会被拒绝。

```powershell
.venv\Scripts\python.exe -m zhengdao.train --output models\adapters\my-v1 --steps 60 --side 512
.venv\Scripts\python.exe -m zhengdao.app serve --open --adapter models\adapters\my-v1
```

训练冻结基础权重，用两个文本编码器和 VAE 预计算条件，再训练 UNet 注意力层的 rank 4 LoRA。输入为目标潜变量加噪、遮罩和遮罩外底图潜变量，损失只计算遮罩内的噪声预测。每批一张，启用梯度检查点。步数 1–500，样本多于步数时按随机种子打乱并抽取。完整模型可能因显存或内存不足而无法训练。资源错误时尝试其他可行策略，不会自动缩小尺寸。样本少时容易过拟合。留出从未训练的照片，用一致的指令和遮罩分别比较加载前后效果，再决定是否长期挂载。省略 `--adapter` 即可恢复基础 SDXL。

## 验证边界

```bash
python -m unittest discover -s tests -v
python tests/check_quality_browser.py
```

浏览器测试需要 Node、Playwright 和 Chromium，可通过 CHROME_BIN 指定浏览器。测试使用合成图和可控的视觉、生成替身来检查交互、重试、下载和认可保存。单元测试使用随机初始化的小型九通道 UNet 在 CPU 上执行真实 LoRA 梯度更新、保存和重新加载。该结果只验证训练机制。完整 8B 和 SDXL 权重的中文理解、视觉质量、速度、峰值显存、Windows NVIDIA 及 Mac MPS 尚待实机验收。
