# 研发记录（未验收）
## V0.1.8-dev.9
- 基线：3b3027e4055917a574426f417aa7d96f1368ab46。
- 任务 1：SDXL 低资源训练，拆分预处理与 UNet 加载，直接读取本地训练图像。保留原始模型、训练尺寸、目标及 LoRA。
- 修正资源估算为分阶段峰值（不是实测），VAE FP32 额外空间计入。
- 新增 tests/test_staged_training.py；本次提交前未执行，需验证 Diffusers unet=None 加载及真实训练。
- 仍需任务 1 的实际前向、反向、优化器及显存峰值验证；之后按顺序推进推理、分割、学习闭环、桌面整合、回归、实机。
- 无用户实机访问；不得将代码提交等同验收。main 保持不变。

## V0.1.8-dev.10
- 任务1：AdamW 禁用 foreach/fused，减少临时分配；每步清理梯度及中间张量；在 PEFT 原始命名空间验证 LoRA B 权重非零及全部权重有限，避免依赖 Diffusers 转换后的键名。
- 实际执行 CPU PyTorch 单元测试 2 项通过：python -m unittest -v test_train_memory（隔离目录，仅 helper 和测试）。对应 Git blob SHA：helper 22fa4f8cab75d93ee915d755f0509b9cf296bc57，test ad89cfba3e6472a91c72f3db9cb7f937fb9b0d74。
- 当前容器没有 diffusers、peft；真实 SDXL 训练、显存峰值及完整回归未执行，任务1仍未验收。后续继续任务2及集成验证，不得将 CPU 小张量测试等同 SDXL 实机。
