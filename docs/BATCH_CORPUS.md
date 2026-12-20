# 批量摄影素材快照

新增 batch_corpus，复用原 corpus.py 的照片解码与 SDXL 训练对目录协议，不改变旧入口。按输入文件夹的第一层拍摄场次分组，至少两个场次，默认约 20% 场次留出（不是照片数量比例）。原图不修改，输出新快照，默认每张 3 组可复现的椭圆/矩形重建遮罩。支持原解码器支持的格式；RAW 需要 rawpy，失败记录在 report.json。

    python -m zhengdao.batch_corpus --input /photos --output /local-data/corpus-v1
    python -m zhengdao.train --corpus /local-data/corpus-v1 --output models/adapters/gen-v1

增加新照片后生成新版本：

    python -m zhengdao.batch_corpus --input /photos --output /local-data/corpus-v2 --previous /local-data/corpus-v1

冻结原留出场次与原留出照片的内容指纹；新照片加入训练场次，新增留出场次照片不进入训练或评估。原留出照片缺失则停止。去除完全重复图片，以及和留出集 64 位 dHash 汉明距离不超过 3 的训练照片（启发式，可能误排除，不能保证识别裁剪、旋转、连拍等所有近重复）。同一原图的所有遮罩属于同一数据划分。原始摄影素材须保持在原目录；增量快照重新构造全量训练对，尚非磁盘增量存储。任何写入失败不发布新快照。输出目录必须位于独立本地数据目录，避免提交素材。

自动生成的是有明确像素真值的遮挡重建训练对，不是人工认可的语义去物、摄影风格或理解模型答案；不会自动训练理解模型，不会自动启用模型。SDXL 训练器已新增完整轮次模式及磁盘缓存（见下）。不同版本 Pillow 可能影响重采样字节一致性。

验证：3 项本地 CPU 文件测试通过，使用五组随机图像测试生成 15 个训练/留出样本、授权区外像素一致、增量后留出文件逐字节一致、完全重复及近重复剔除、缺少原留出图失败、模拟写入失败不发布及禁止覆盖。测试使用与仓库 corpus.py 相同的解码逻辑，非全仓库回归、RAW 相机实测或完整 SDXL 训练。

## 全量训练轮次（第二次提交）

    python -m zhengdao.train --corpus /local-data/corpus-v1 --output models/adapters/gen-v1 --epochs 2 --cache-dir /local-data/cache

--epochs 每轮随机遍历全部训练对（最多 100 轮），与 --steps 互斥；不指定时仍默认抽样 60 步。预计算的六类张量逐样本保存到本机临时 Safetensors 文件，训练时仅加载当前样本。正常退出或 Python 异常时清理缓存，异常断电可能留下临时目录，缓存应在私有目录。预计算阶段仍需要文本编码器及 VAE 的显存，现使用[统一自适应训练调度](ADAPTIVE_TRAINING.md)，固定 CUDA 门槛已移除。候选生成到临时目录，训练与元数据保存均成功后才发布。状态 candidate_unverified，未自动激活。

为避免已认可编辑来自留出照片造成数据泄漏，指定 --corpus 时只用该快照的 train 样本，不再隐式混入 personal-dir/accepted；不指定 --corpus 时仍使用认可样本。下一阶段需要对认可编辑和照片库进行统一分组，再允许混合训练。

3 项本地 CPU 单元测试通过：3500 个样本、2 轮、7000 次访问覆盖和随机顺序复现，旧步数接口限制及错误输入，真实 PyTorch 张量 Safetensors 缓存无损读回。完整 SDXL 训练及集成入口尚无真权重验收，不承诺显存峰值。
