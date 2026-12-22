# 统一自适应训练调度（候选）

SDXL 生成模型和 Qwen3-VL 理解模型共用 adaptive_training.py。取消固定 10 GiB CUDA 准入门槛及视觉模型仅 CUDA BF16 限制。按本地 Safetensors 权重文件体积和实时可用 RAM/VRAM 估算可尝试策略，不按显卡型号分支。保留相同基础模型、训练数据、分辨率、LoRA rank、学习目标、训练轮次及随机种子；精度/设备变化并不保证数值逐位一致。

策略按资源选择：CUDA BF16 直训（不支持 BF16 时使用 FP32），或 CPU 预计算加 PyTorch save_on_cpu 反向传播保存张量卸载；MPS FP32（统一内存）；CPU BF16、CPU FP32。SDXL 继续使用临时磁盘潜变量缓存及梯度检查点。Qwen 保留非重入梯度检查点，可训练 LoRA 参数 FP32。尝试失败时仅对已识别的内存/后端算子错误释放资源并重新探测，从原始输入重新训练或评估；不会缩减训练样本、降低分辨率、换小模型或自动使用未经验证的权重。数据和数值错误不自动重试。断点恢复候选现已接入，见 [训练中断恢复](CONTINUAL_TRAINING.md)；完整模型及跨设备恢复未验收。候选记录 training_policy；视觉留出集对照使用同一策略，记录 evaluation_policy。

使用原训练命令即可，不用新增硬件参数。权重大小估算非峰值保证；CPU fallback 也必须具有足够 RAM。save_on_cpu 不会自动将全部模型参数逐层从磁盘搬运到 GPU；现阶段仍要求冻结模型能在所选计算设备中驻留。4B 原始 Qwen 权重本身约 8.89 GB（8.28 GiB），超过 6GB GPU 容量；16GB RAM 的 CPU 训练能否运行仍取决于可用内存和实测峰值，6GB GPU 能否实际完成 SDXL 训练仍待验证。本阶段未加入 QLoRA、参数分块卸载、多设备协同、操作系统强制终止后的自动恢复或训练中途动态切换；也未改变统一界面。禁止把候选实现标为全硬件支持。

验证：本地 PyTorch CPU 环境 5 项新增测试通过（不同可用资源策略、模拟 OOM 后自动重新探测和 CPU 重试、错误传播、真实小型 BF16 网络反向更新、CPU 保存张量梯度一致）。与此前隔离样本/训练测试合计 18 项通过；两训练器与评估代码 py_compile 通过。此环境缺少 diffusers、transformers、peft 和 GPU，未执行完整仓库、真实 SDXL/Qwen、Windows 3060 6GB 或 Mac MPS 训练。需要真实模型实机测试后才确认兼容性。

参考 PyTorch 原生保存张量卸载：https://docs.pytorch.org/docs/stable/autograd.html#torch.autograd.graph.save_on_cpu

