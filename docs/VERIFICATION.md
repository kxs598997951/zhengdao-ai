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
