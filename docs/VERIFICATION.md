# 验证记录 · 2026-12-19

环境为 Linux x86_64 CPU、Python 3.12、OpenCV 4.14 / ONNX Runtime 1.32 / Pillow 13；另用 Chromium 通过网页实际操作。没有在用户 Mac、朋友的 Windows 或公司 GPU 主机上执行。没有购买算力或运行训练。

| 检查 | 结果 |
| --- | --- |
| Python 管线 | 9/9 通过，包含真实 LaMa（不是 mock） |
| 浏览器真实链路 | 文件加载、框选、中文识别、LaMa、PNG 下载、原图/结果切换、边缘扩展通过；未发出外部请求 |
| 原尺寸回贴 | 6048×4032 合成 RGB 测试图，PNG 解码与编码前一致，遮罩外零变化 |
| 真实 LaMa 合成对照 | 400×260 受控背景，遮罩内平均绝对误差从 114.809 降为 1.142（8 位每通道），遮罩外零变化。数值不是摄影作品质量评分 |
| LaMa 作者公开示例 | 640×800 图像与配套蒙版，真实 CPU 推理后 40,589 个像素改变，均在授权区内；未把原图或权重放进仓库 |
| 引擎契约 | ComfyUI 上传、排队、取结果与 LoRA 接线；Ollama 图片请求及中文回复解析，以 HTTP 测试替身验证。未验证实际 SDXL、LoRA 或 Qwen 模型效果 |
| 输入与防误操作 | EXIF 旋正、透明限制、PNG/JPG 尺寸、跨域拒绝、空遮罩/取样越界拒绝、命令行不覆盖已存在文件 |

## 复核

```bash
.venv/bin/python -m unittest discover -s tests -v
ZD_TEST_LAMA="$(pwd)/models/lama_fp32.onnx" .venv/bin/python -m unittest discover -s tests -v
```

未指定 `ZD_TEST_LAMA` 时真实模型测试会明确跳过，不计作通过。浏览器复核可用环境内安装的 Node 和 Playwright，然后执行 `ZD_TEST_LAMA=/绝对路径/lama_fp32.onnx sh tests/check-browser.sh`。可用 `PLAYWRIGHT_MODULE` 指定模块位置、`CHROME_BIN` 指定浏览器路径。

公开测试素材来自 [Carve/LaMa-ONNX 固定版本](https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444) 的 `image.jpg` 与 `mask.png`；合成图由测试代码现场构造。本记录不代表真实摄影作品的边缘自然度、复杂纹理质量、M2 速度、显存、色彩管理或 Safari 兼容性验收。

---

# V0.1 统一工具验收记录 · 2026-12-19

上面的记录保留作上一个 LaMa 检查点。以下是继续研发后的统一界面验收，不把接口替身计入真实模型证据。

## 功能与证据

| 项目 | 实际验证 |
|---|---|
| 1. 智能物体消除 | 浏览器框选 + GrabCut 分割 + 真实 LaMa ONNX + PNG 下载；授权区以外逐像素不变。 |
| 2. 生成式填充 | 在同一浏览器页对 640×427 摄影图的天空作中文指令填充；实际 SD 1.5 专用九通道 Inpainting，10 步、384 局部预算、固定种子 42。生成约 60.6 秒（含首载）；13,262 个像素在遮罩中，13,110 个改变，遮罩外 0。 |
| 3. 生成式扩展 | 同一页面、同一 SD 引擎将照片右侧扩 128 像素，生成约 40.4 秒；结果 768×427，新增区不同于简单边缘复制；原矩形逐像素一致。 |
| 4. 局部修复 | 浏览器画笔修复与 PNG 导出实测，授权区外 0 变化。 |
| 5. 仿制图章 | 浏览器取样点、落点和遮罩实测；导出逐像素验证等于原图取样、遮罩外 0 变化。 |
| 6. 图像理解及中文指令 | 真实 Qwen3-VL-2B Instruct Q4 + Q8 视觉投影识别了样图中式古塔、红色墙体和湖面，通过 JSON 契约返回可用生成提示并接入填充；该次约 17.9 秒。模型建议不改变遮罩。 |
| 7. 原图风格自适应 | 图片上下文进入真实扩散推理，局部颜色偏移单元测试通过；摄影示例对比可见天空颜色延续，复杂枝叶扩展有偏软与结构不连续。没有声称所有照片风格一致。 |
| 8. 非编辑区域像素保护 | 解析浏览器真正提交的 PNG 蒙版，与输出像素逐点比对；两次真实生成都未写入保护区。 |
| 9. 原始分辨率高清输出 | 6048×4032 的 PNG 管线测试尺寸一致、未改区一致。摄影样张的生成填充维持 640×427；扩图保留原尺寸矩形。JPG 有损，不具同样像素保证。 |

核验环境：Linux x86_64 CPU、约 9.7 GiB 内存，Python 3.12、PyTorch 2.8.0 CPU、Diffusers 0.39.0、Transformers 4.57.6、ONNX Runtime 1.32，Chromium。三种推理器使用真实固定权重；网页操作未发出外部网络请求。未用用户的照片或商业云算力。模型和运行包按固定版本及 SHA-256 在缓存资源上重新校验并安装。

查验样张：[scikit-learn 工程摄影示例 `china.jpg`](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/images/china.jpg)，本次文件 SHA-256 `8378025ad2519d649d02e32bd98990db4ab572357d9f09841c2fbfbb4fefad29`，原图和生成图均不提交。本地生成采用安全检查器，早期一次合成样张被拦截，无输出；没有关闭或绕过检查。它能触发误拦，工作台会反馈错误，不拿占位图当结果。

## 复现与未测

```bash
# V0.1 基础、保护与真实 LaMa
ZD_TEST_LAMA="$(pwd)/models/lama/lama_fp32.onnx" .venv/bin/python -m unittest discover -s tests -v
ZD_TEST_LAMA="$(pwd)/models/lama/lama_fp32.onnx" sh tests/check-browser.sh
# 同一个页面的真实 Qwen → 真实填充 → 真实扩图
ZD_FULL_PHOTO=/本地路径/china.jpg sh tests/check-full-browser.sh
```

Node 测试需要 Playwright 和 Chromium；可通过 `PLAYWRIGHT_MODULE` 和 `CHROME_BIN` 指定安装位置。可在测试脚本里指定 `ZD_FULL_TEST_DIR` 保留图片和记录。部署默认 512 局部预算、18 步；上表耗时不代表默认参数或 Mac 的实际性能。

**未验收**：Mac M2、Windows RTX 和公司 Linux GPU 的实机速度及兼容性；外接 SDXL / LoRA 真实权重、Krita 插件联动；多场景艺术质量、超大区域生成清晰度及 Safari。电脑当前未接入，不把 Linux Chromium 记录代替 Mac 实测。
