# 理解模型学习（候选实现，尚未验收）

本阶段在原有 SDXL UNet LoRA 之外增加 Qwen3-VL 理解模型监督微调入口。原 GGUF 推理链及工作台不变；训练候选不会自动挂载。训练需要本地原始 Qwen3-VL Instruct Safetensors 模型目录，而非 GGUF；V0.1.7 默认不自动准备原始权重。4B 原始权重固定于 Qwen 官方提交 ebb281ec70b05090aa6165b016eac8ec08e71b17，下载到 models/qwen4-original，沿用 requirements-quality.txt。已下载的 8B 权重和断点保留在原目录，不混用。只有确认需要视觉训练时，才可用 Windows 项目 .venv 中的 Python 执行 `scripts/bootstrap.py --training-assets --prepare-only`（Mac 可执行 `bash scripts/start-mac.sh --training-assets --prepare-only`），补齐约 8.89 GB 原始 4B 权重。6GB 显存的实际训练方案尚未通过验证，因此不建议为首次试用提前下载。现共用[统一自适应训练调度](ADAPTIVE_TRAINING.md)，按本地权重大小与实时资源尝试 CUDA、MPS 或 CPU，不自动换较小模型。真实模型兼容性仍未验收。

## 数据与命令

清单为本机 UTF-8 JSONL，每行必须含 split(train/holdout)、group(拍摄场次)、task(plan/review)、question、reviewed(true)、images(按现有 quality.py 工作台图像顺序，包含 label 和相对 path)、answer(对应 PLAN 或 JUDGE 的完整 JSON)。所有图片必须处在清单目录内。训练和留出不能共用组或相同解码 RGB 图像；尚不检测近重复/跨目录同场次。只有人工确认正确的答案才能标 reviewed，不得把未经核实的模型自评当正确标签。原始摄影素材批量构造语义标签尚未实现。

示例（从仓库根目录执行）：

    python -m zhengdao.vision_learning --base models/qwen4-original --manifest local-data/labels.jsonl --output models/adapters/vision-v1 --steps 100

续训加 --parent models/adapters/vision-v1，指定新输出目录。仅继承 LoRA 参数，重新初始化优化器，不是断点恢复。冻结原始模型，训练语言模型注意力投影的 LoRA；只对助手答案 token 计算损失。训练产物使用 Safetensors，附带数据清单哈希、权重哈希、训练参数和父目录，状态 candidate_unverified。严禁提交原片、清单或权重。

## 证据与未完成项

新增四项 CPU 单元测试在隔离环境执行通过：同组泄漏、重复图片泄漏、人工复核必需、助手 token 屏蔽与小型 PyTorch 网络真实梯度更新（冻结层不变）。测试用提取的 quality.py 字段规范和替代 processor，不是完整仓库回归，不是 Qwen 真权重、PEFT 保存/加载或 Windows GPU 验收。本环境没有 transformers、peft 或真实模型权重。

仍需实现并验收：原始素材自动语义数据构造、真实 Qwen LoRA 训练及加载、真实权重训练前后留出集对比、候选权重审批/回滚、统一工作台挂载，以及 Mac MPS / RTX 3060 / 5070 实机资源策略。禁止宣称这些功能已完成。

## 权重与留出集验证（第二次接管提交）

训练前后对基础模型文件、数据清单、所有输入图片以及父 LoRA 文件做 SHA-256 校验。候选保存 adapter_config.json 和 adapter_model.safetensors 的指纹。父权重必须匹配基础模型及已记录的文件指纹；旧候选缺少指纹时拒绝续训。训练数据可更新，父权重不限制使用同一清单，但评估当前候选必须使用其训练时固定的留出清单。

    python -m zhengdao.vision_validation --base models/qwen4-original --manifest local-data/labels.jsonl --adapter models/adapters/vision-v1 --report local-data/vision-v1-eval.json

相同留出样本分别运行原始模型与适配器模型（贪心生成，不随机采样）。保留 vision_eval.py 的助手 token 损失对比，另记录生成回答 JSON 格式、规划操作准确性、复核三项布尔值准确性及评分绝对误差。默认每任务至少 20 条、两组；所有候选 JSON 合法、两类任务控制字段不退步且至少一类进步才通过结构化初筛。不评定自由文本语义、照片修复效果或统计显著性；即使初筛通过也不自动启用权重。报告保存在本地。

第二次本地隔离测试新增三项通过（指纹变化拒绝、严格类型、成对控制字段对照及不自动批准），合计 7 项；真实 Qwen 前后推理尚未执行。基础模型文件清单限定为平铺 Hugging Face 格式，近重复及并发文件修改仍需进一步强化。

