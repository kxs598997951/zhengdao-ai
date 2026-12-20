# SDXL 权重注册表（候选）

训练成功并不等于质量合格。新训练候选必须有与当前基础模型匹配的训练元数据、有与候选权重哈希绑定的重建初筛报告、至少 20 个留出样本及人工独立语义审核记录才能登记；登记不自动激活。另行激活后，工作台下次正常启动默认使用注册表选定的版本。激活与回滚以原子 JSON 替换；权重、报告或训练元数据变动时拒绝加载。回滚可恢复历史版本，直至原始基础模型。保留旧权重文件，不覆盖或删除。

命令（开发者入口，尚未接入 UI）：

    python -m zhengdao.model_registry --base models/sdxl approve v1 --adapter models/adapters/gen-v1 --report local-data/validation-v1.json --reviewer reviewer --notes "实际人工复核记录"
    python -m zhengdao.model_registry --base models/sdxl activate v1
    python -m zhengdao.model_registry --base models/sdxl rollback

默认本地 ~/.zhengdao-ai/generation_registry.json；编辑器自定义 personal-dir 时需使用对应 --registry。重启编辑器应用切换。显式 --adapter 仍作为开发者实验对照入口，不经过准入并在 API 状态、输出报告标记 experimental。正式激活与登记不能并发修改注册表，当前无多进程锁。没有可信的自动生成验证报告来源证明：旧 validation.py 接受外部预测文件，必须由审核人实际核验预测与权重对应、自然度、光影、保护区域及历史任务回归，不得只填形式化备注。文件哈希不是签名或防恶意篡改机制。当前仅 SDXL；Qwen 候选尚未接入正式工作台。

实际本地 3 项注册表单元测试通过（审批与激活分离、两次回滚至基线、失败候选拒绝、文件修改拒绝、模拟写盘失败保留原指针）。与本轮检查点/历史回放合计 6 项通过。测试使用文件夹和模拟权重文件，不是实际生成模型训练、图像质量或完整应用回归。
