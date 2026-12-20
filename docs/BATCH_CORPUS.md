# 批量摄影素材快照

新增 batch_corpus，复用原 corpus.py 的照片解码与 SDXL 训练对目录协议，不改变旧入口。按输入文件夹的第一层拍摄场次分组，至少两个场次，默认约 20% 场次留出（不是照片数量比例）。原图不修改，输出新快照，默认每张 3 组可复现的椭圆/矩形重建遮罩。支持原解码器支持的格式；RAW 需要 rawpy，失败记录在 report.json。

    python -m zhengdao.batch_corpus --input /photos --output /local-data/corpus-v1
    python -m zhengdao.train --corpus /local-data/corpus-v1 --output models/adapters/gen-v1

增加新照片后生成新版本：

    python -m zhengdao.batch_corpus --input /photos --output /local-data/corpus-v2 --previous /local-data/corpus-v1

冻结原留出场次与原留出照片的内容指纹；新照片加入训练场次，新增留出场次照片不进入训练或评估。原留出照片缺失则停止。去除完全重复图片，以及和留出集 64 位 dHash 汉明距离不超过 3 的训练照片（启发式，可能误排除，不能保证识别裁剪、旋转、连拍等所有近重复）。同一原图的所有遮罩属于同一数据划分。原始摄影素材须保持在原目录；增量快照重新构造全量训练对，尚非磁盘增量存储。任何写入失败不发布新快照。输出目录必须位于独立本地数据目录，避免提交素材。

自动生成的是有明确像素真值的遮挡重建训练对，不是人工认可的语义去物、摄影风格或理解模型答案；不会自动训练理解模型，不会自动启用模型。旧 SDXL 训练器仍有最多 500 步及样本预计算限制。不同版本 Pillow 可能影响重采样字节一致性。

验证：3 项本地 CPU 文件测试通过，使用五组随机图像测试生成 15 个训练/留出样本、授权区外像素一致、增量后留出文件逐字节一致、完全重复及近重复剔除、缺少原留出图失败、模拟写入失败不发布及禁止覆盖。测试使用与仓库 corpus.py 相同的解码逻辑，非全仓库回归、RAW 相机实测或完整 SDXL 训练。
