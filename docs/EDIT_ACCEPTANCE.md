# 第四阶段独立验收

## 1. 软件全量回归

在项目根目录使用原有虚拟环境执行（Windows PowerShell）：

```powershell
.\.venv\Scripts\python.exe -m zhengdao.regression_runner --output .\local-data\regressions\run-001
```

以本版本的 tests/required-regression.json 为最小必测清单，同时执行新增的测试模块。每模块单独启动子进程并记录日志、失败、错误、跳过和超时；未执行、超时、跳过均不计为全量通过。输出目录必须是新目录。不要同时运行修图、训练或其他评估。测试不会主动下载模型。

## 2. 独立真实照片

准备与训练素材、训练快照分开的新目录，至少 20 张未参与训练的照片，至少 4 个拍摄场次、4 种场景、4 种区域形态，去除、填充、扩图各至少 2 例。场景和形态标签仅用于覆盖统计，不参与模型路由。使用真实照片、非生成示意图；至少包括不规则、狭长、遮挡、分离区域，以及人物邻近区域。

每个局部编辑案例由标注人提供原始尺寸的二值 PNG 目标遮罩（target，白色为目标）和可选授权遮罩（allowed，白色为可编辑范围，默认等于 target）。标注不得输入模型。扩图用 padding = [左, 上, 右, 下]。cases.json 是案例数组，示例仅说明字段，不代表已验收：

```json
[
  {"id":"case-01","group":"session-01","scene":"自然光人像","geometry":"狭长遮挡","instruction":"去除遮挡的飘带，保留人物五官","intent":"remove","source":"01.jpg","target":"01.target.png","allowed":"01.allowed.png","annotator":"标注人A"},
  {"id":"case-02","group":"session-02","scene":"建筑","geometry":"画布边缘","instruction":"向右扩展自然背景","intent":"outpaint","source":"02.jpg","padding":[0,0,256,0],"annotator":"标注人A"}
]
```

真实模型运行：

```powershell
.\.venv\Scripts\python.exe -m zhengdao.edit_acceptance --root F:\acceptance-photos --cases F:\acceptance-photos\cases.json --output .\local-data\acceptance\run-001 --training-corpus F:\training-snapshots\snapshot-01
```

每份历史训练清单可通过重复 --training-corpus 提供；只检查已提供的清单及近似重复，不证明预训练语义新颖性。未提供清单时仍可诊断，但不得通过正式验收。运行使用当前正常桌面推理的模型选择、SAM2 和生成质量逻辑，模型权重前后摘要绑定；生成结果及实际自动遮罩以 PNG 保存，记录原图保护、IoU、召回、精确率、越界像素及逐案例失败原因。暂定定位软件验收阈值：IoU ≥ 0.70、召回 ≥ 0.85、精确率 ≥ 0.90，授权范围外修改为零。阈值不是已验证真实模型性能。输出目录不得覆盖旧证据，不自动进入学习库。

## 3. 独立人工复核

另一名审核人应逐张对照原图、目标、实际遮罩和输出 PNG，分别判断 intent、identity、geometry、texture、lighting、seam。reviews.json 是数组，每例包含 id、output_sha256（报告中对应值）、上述六个布尔字段和非空 reason。不得把模型自己的评分或自动复核当成人工证据。

```powershell
.\.venv\Scripts\python.exe -m zhengdao.edit_acceptance review --output .\local-data\acceptance\run-001 --reviews F:\reviews.json --reviewer 审核人B --declare-independent
```

人工独立性由操作者声明，并非系统核实。仅真实模型运行、模型绑定成功、覆盖充分、已提供历史训练清单、全部软件指标和人工项目通过时才生成 accepted=true。此验收与训练适配器的正式注册激活相互独立。
