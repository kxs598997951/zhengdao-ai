# 理解模型学习（候选实现，尚未验收）

本阶段在原有 SDXL UNet LoRA 之外增加 Qwen3-VL 理解模型监督微调入口。原 GGUF 推理链及工作台不变；训练候选不会自动挂载。训练需要本地原始 Qwen3-VL Instruct Safetensors 模型目录，而非 GGUF；沿用 requirements-quality.txt。当前只开放 CUDA BF16，按实际权重文件大小估算资源门槛（额外 5 GiB 显存、8 GiB 可用 RAM）。门槛不是显存峰值保证，不会自动换较小模型。

## 数据与命令

清单为本机 UTF-8 JSONL，每行必须含 split(train/holdout)、group(拍摄场次)、task(plan/review)、question、reviewed(true)、images(按现有 quality.py 工作台图像顺序，包含 label 和相对 path)、answer(对应 PLAN 或 JUDGE 的完整 JSON)。所有图片必须处在清单目录内。训练和留出不能共用组或相同解码 RGB 图像；尚不检测近重复/跨目录同场次。只有人工确认正确的答案才能标 reviewed，不得把未经核实的模型自评当正确标签。原始摄影素材批量构造语义标签尚未实现。

示例（从仓库根目录执行）：

    python -m zhengdao.vision_learning --base models/qwen-original --manifest local-data/labels.jsonl --output models/adapters/vision-v1 --steps 100

续训加 --parent models/adapters/vision-v1，指定新输出目录。仅继承 LoRA 参数，重新初始化优化器，不是断点恢复。冻结原始模型，训练语言模型注意力投影的 LoRA；只对助手答案 token 计算损失。训练产物使用 Safetensors，附带数据清单哈希、权重哈希、训练参数和父目录，状态 candidate_unverified。严禁提交原片、清单或权重。

## 证据与未完成项

新增四项 CPU 单元测试在隔离环境执行通过：同组泄漏、重复图片泄漏、人工复核必需、助手 token 屏蔽与小型 PyTorch 网络真实梯度更新（冻结层不变）。测试用提取的 quality.py 字段规范和替代 processor，不是完整仓库回归，不是 Qwen 真权重、PEFT 保存/加载或 Windows GPU 验收。本环境没有 transformers、peft 或真实模型权重。

仍需实现并验收：原始素材自动语义数据构造、真实 Qwen LoRA 训练及加载、基础模型身份与父权重验证、训练前后留出集对比、候选权重审批/回滚、统一工作台挂载，以及 Mac MPS / RTX 3060 / 5070 实机资源策略。禁止宣称这些功能已完成。
