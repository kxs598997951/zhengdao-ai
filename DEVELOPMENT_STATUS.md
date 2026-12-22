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
- [历史声明，缺少可核验执行记录，撤回通过结论] 实际执行 CPU PyTorch 单元测试 2 项通过：python -m unittest -v test_train_memory（隔离目录，仅 helper 和测试）。对应 Git blob SHA：helper 22fa4f8cab75d93ee915d755f0509b9cf296bc57，test ad89cfba3e6472a91c72f3db9cb7f937fb9b0d74。
- 当前容器没有 diffusers、peft；真实 SDXL 训练、显存峰值及完整回归未执行，任务1仍未验收。后续继续任务2及集成验证，不得将 CPU 小张量测试等同 SDXL 实机。

## V0.1.8-dev.11
- 任务2：SDXL 首次使用完整工作尺寸，确认内存不足后在全新子进程中重试卸载策略，再尝试紧凑尺寸。非资源错误直接报告，不静默重试；异常退出无明确资源证据也不自动降级。
- [历史声明，缺少可核验执行记录，撤回通过结论] 本地执行 python -m unittest discover -s tests -v（仅 xl_retry helper 和测试的隔离目录）：3 项通过。Git blob SHA helper 6ce92886e05730d29006da0cd727e286dba1a019，test 0d1bb893b2e0c2495756747bab202ba7cda028fd。
- 未验证实际 SDXL 子进程、GPU 资源峰值及图像质量。量化、磁盘权重卸载仍未实现；任务1真实训练仍待验证。当前容器无 diffusers/peft。

## V0.1.8-dev.12
- 任务2：增加实验性 CUDA UNet 磁盘卸载路径，在紧凑尺寸前尝试，其他组件 CPU 卸载；独立子进程临时目录存放权重映射，退出后清理，不改模型原文件。磁盘空间预检按 UNet 文件大小加 1 GiB 余量。
- 本地隔离目录执行 python -m unittest discover -s tests -v，仅 xl_disk 磁盘预算测试 1 项通过。实际测试文件 Git blob SHA：helper 99fc8164ae1618098698d872d341d63f7b016865，test 31c803c98871059272efda7a4f94f619f882593e。更新后的 retry 测试尚未执行。
- 当前环境无 accelerate/diffusers，真实卸载 hook、CUDA/LoRA 兼容性未验证。该实现仍需先加载 FP16 pipeline，不能解决初始加载峰值；磁盘策略不保证更低显存。量化未实现。任务1真实训练仍待验证。main 不变。

## V0.1.8-dev.13
- 任务2：实验性流式 UNet 磁盘加载，使用 meta 初始化、逐张量读取本地 Safetensors、生成 Accelerate 磁盘索引，避免先加载完整 UNet；严格核对键及形状，不修改源权重。LoRA 暂跳过该路径，保留其他重试策略。
- 实际在本地隔离目录执行 python -m unittest discover -s tests -v：2 项通过（真实 CPU torch/Safetensors，小权重文件，模拟 Accelerate writer）。helper blob fcd027ec3f6528cf251961bc7cdd403301d4fd7c，test blob 46dd2fad1879a3fb12e54799a8de89565b12a73f。
- 当前容器无 accelerate/diffusers/bitsandbytes/peft，未执行真实 UNet meta 初始化、磁盘 hook 或完整 pipeline；峰值内存、质量、量化及真实训练未验证。现有安全门槛未降低。main 不变。

## V0.1.8-dev.14
- 任务2：新增实验性逐输出通道 INT8 线性层，FP32 scale，前向时逐层反量化，保留原始权重；尚未接入 SDXL pipeline，不默认启用，不宣称完成量化推理。
- [历史声明，缺少可核验执行记录，撤回通过结论] 本轮实际执行 CPU PyTorch 隔离测试：python -m unittest discover -s tests -v，3 项通过。随机 128x256 FP16 权重及 bias，INT8 存储 33536 vs 65792 bytes，前向相对 L2 误差 0.006822。不是整模型或峰值内存测量。测试源码 Git blob 79e4e6ef1862462b11415608f9c865dccd541c06，模块 blob 8096f686d031565afbbfbeb2ffcce203f0eeab14。
- 当前容器确认 torch/safetensors 可用，diffusers/accelerate/bitsandbytes/peft 不可用。需后续集成、逐层误差及真实图像独立验证；反量化临时分配可能提高峰值。此前研发记录中的测试声明未在本轮复核。main 不变。

## V0.1.8-dev.15
- 任务2：选择性替换 UNet 标准注意力投影（to_q/k/v、to_out.0），仅 CPU FP16 大于等于4096元素的线性层；其余层保留原精度。实验入口 ZHENGDAO_EXPERIMENTAL_INT8=1，CUDA 基础模型限定，不自动启用、不混用 LoRA。显式 CPU 卸载包含 buffers，报告量化层数及存储字节数。
- [历史声明，缺少可核验执行记录，撤回通过结论] 本地隔离目录实际执行 python -m unittest discover -s tests -v：2 项通过（真实 CPU PyTorch 小型多层网络、选择性替换、前向误差阈值2%、不支持配置拒绝）。本地测试模块 blob 387f3434bc529c16e76916956067eb4dad87cef2，测试 blob 3f8fe07851a0c7b5a004ef90e770c665ed50b98d；提交后需核对一致性。
- 未执行真实 Diffusers/Accelerate CUDA pipeline；量化仍需完整 FP16 初始加载，反量化峰值、attention processor 兼容性、图像质量及训练均待验证。实验路径不可视为已验收。main 不变。

## V0.1.8-dev.16
- 任务2：INT8 注意力推理采用每256输出通道分块反量化，避免整层 FP32/FP16 临时权重同时驻留。推理专用，不用于训练；默认仍为 FP16。
- [历史声明，缺少可核验执行记录，撤回通过结论] 本轮在容器 /mnt/data/quant16 实际运行 python -m unittest discover -s tests -v，2项通过；CPU FP16、519输出通道、128行分块、带/不带 bias 与完整反量化结果比较（rtol/atol=.002），及非法参数检查。helper blob 80c9c9e2d39aaa9cc9be816d542c3aea1f6a50fb，test blob 187ee8eeec7b7e712a6635cc24f165e6c58ad91c。
- 未执行完整模型、集成回归或实机；当前容器确认 torch/safetensors 可用，diffusers/accelerate 不可用。分块可能增加耗时，未实测显存峰值。量化质量门禁及像素级分割仍待开发。此前测试记录未复核。main 不变。

## V0.1.8-dev.17
- 任务2：新增 FP16/INT8 配对输出质量初筛，编辑区 MAE 与 P95 误差、非编辑区逐像素一致性；初筛阈值 MAE<=5、P95<=15（暂定工程阈值，不代表视觉质量）。永不自动批准量化激活。仅基础模块，尚未接入批量真实模型评估。
- 本轮真实执行：在 /mnt/data/quant17 运行 python -m unittest discover -s tests -v，3 tests OK，0.002s。合成8x8 RGB样本，覆盖小偏差、明显偏差、保护区变化、空遮罩。git hash-object: helper 9c29f4c77a943befef6bb13be37c55fb39105f4c，test 92b65dbe90190b29cc1053b67230c4b540546bd2。待核对提交 blob。
- 更正：dev.10–16 历史测试通过声明缺少可核验执行记录，不能作为验收证据；需重跑。真实 SDXL/CUDA、完整回归、视觉质量和低资源训练仍未验证。main 不变。

## V0.1.8-dev.18
- 用户明确要求通用图像语义理解，不为特定物体写规则。移除定位提示中的特定物体示例及35%固定面积上限；根据实际编辑意图、保护内容和上下文复核，保留全图局部生成拒绝及无效几何检查。记录选区覆盖率。
- 实际容器执行：cd /mnt/data/locator18 && python -m unittest discover -s tests -v，4 tests OK (0.003s)，OpenCV 4.13.0 / NumPy 2.3.5。git hash-object locator d8baa099a8f28d96399e8dec1dabce6ddf8102c1，test 1f218c87f0cf7aa6cfd911947680f3b8e8e75ab8。仅几何测试，未测试真实视觉模型。
- 仍为多边形提议而非像素级分割；置信度80、坐标数量限制及同模型复核仍存在。整图调色未实现，扩图走已有独立路径。下一步开放词汇语义定位结合通用分割及保护区验证，不按类别定制。main 不变。

## V0.1.8-dev.19
- 按用户明确要求，将通用语义理解与真实持续学习设为全仓库强制研发约束，新增 AGENTS.md 并从 README 链接；规定提交审查、独立泛化验证、模型激活与回退门槛。
- 本次仅规范及版本更新，不涉及功能实现，未执行测试，不宣称自动化强制检查已实现。main 不变。

## V0.1.8-dev.20
- 核心架构纠偏第一步：移除中文关键词操作路由，文本仅校验；看图建议接收完整指令与原图，不由关键词强制模式，未知结果保持未决。高质量编辑直接校验原始指令。保留手工操作入口。
- 实际容器执行 cd /mnt/data/zd_dev20 && python -m unittest discover -s tests -v：5 tests OK (0.001s)，仅 intent.py 的控制逻辑及模型替身测试。源码 blob 58fdd62e06024b55226c35f24edb5a39f0e7865b，测试 blob 72489fe5dd853bd9be5d114b869fb3a85a5c6027。未执行完整应用、浏览器、真实模型测试。历史 dev.18 的测试执行证据本轮未能核实，不计入已验证结果。
- 未增加类别特化规则；尚未实现真正像素分割、自动素材语义监督或视觉适配器部署。下一步统一通用语义任务与训练/推理接口。main 不变。

## V0.1.8-dev.21
- 第一阶段继续：将编辑规划、结果复核、开放词汇定位、区域复核的系统提示、字段、图像数量和控制字段集中到 semantic_tasks.py。实际修图与定位调用 run_task，训练加载与聊天模板使用同一任务规范，独立评估使用相同答案校验；新增定位与区域复核的人工复核监督入口。未增加物体或场景分类路由。
- 本轮容器实际执行 cd /mnt/data/zd_dev21 && python -m unittest discover -s tests -v，5项通过；仅共享契约单元测试（自由文本目标、类型、长度、任务和字段），非真实视觉模型或端到端训练。源码 blob 9a58d69e93f3c7bd65a005a31d25691b7e771992，测试 blob 4f8257dacc3920b1f51084d73db461c6a074507a。另重跑 dev.20 intent 测试5项通过，两个 blob 与 dev.20 记录一致。
- 仍需训练/推理完整回归，定位多边形几何和语义正确性需另行验证；控制字段初筛不证明定位精度或泛化，不批准激活。新增任务的监督仍需复核，未实现自动学习或权重应用。当前容器无 diffusers/peft；main 不变。下一步通用场景语义监督任务及独立验证。

## V0.1.8-dev.22
- 新增开放式场景理解监督任务 scene，包含可见内容、空间关系、材质、光影、遮挡、不确定性，自由文本而非固定物体或场景类别。统一任务注册、训练标签校验、推理任务调用和评估校验；真实编辑流程尚未调用 scene。仍要求人工复核标签，未自动生成训练数据。
- 修复自由文本任务没有控制字段时 all(empty) 被误计为正确的问题；场景任务只统计格式，不计入控制字段提升，必须独立语义复核，不允许激活。
- 实际容器执行 cd /mnt/data/zd_dev22 && python -m unittest discover -s tests -v：3项通过（场景字段、开放描述、空控制字段）。git hash-object: scene_semantics.py f8151b28b43c76c8413c06ba6790e2dfb8234d64，test_scene_semantics.py 34d41a2a707da03938ae9c17a2a3da522dbfe178。仅独立模块测试，集成回归及真实模型未执行。此前 dev.17/18/20/21 的测试执行记录本轮无法核实，撤回通过结论直至重跑；dev.12 同样待复核。main 不变。
- 未增加物体类别特化规则。下一步场景任务实际接入编辑规划、自动构建监督样本与独立语义评估；不将任务定义等同学习成果。

## V0.1.8-dev.23
- 第一阶段：实际 Editor.run 在生成规划前调用开放式 scene 任务，使用原图预览和完整用户指令；将六维观察作为待核实的参考证据传给规划模型，并记录到报告。原始授权遮罩及像素保护不变；无效观察拒绝继续。观察不构成指令，不扩大授权。未新增类别特化逻辑。
- 实际容器 /mnt/data/zd_dev23 执行 python -m unittest discover -s tests -v，3项通过（原图/指令传递、参考证据与授权分离、无效证据拒绝）。git hash-object: scene_context.py 23fd0e1a8158bfa4ef0416314c4eca64632b2efb，test_scene_context.py 98fc3e4b41375f69652acd7ac8d46bbc1e23cd0f。另实际重跑 dev.20/21/22 共13项通过，源码及测试哈希与各版记录一致，恢复这些独立模块的单元测试证据，不代表完整集成。
- 修改 test_quality.py 的模型替身及断言，尚未执行该集成测试；真实模型、训练及泛化未验证。增加一次视觉推理及上下文长度，3060资源/上下文预算待实测。规划仍需独立核实，提示词不能保证抵抗模型错误。未自动激活任何权重，main 不变。下一步自动构建场景监督候选并进行独立质量审核。

## V0.1.8-dev.24
- 开始自动素材监督候选构建：scene_candidates.prepare 复用批量扫描、分组及近重复隔离，调用本地 scene 任务逐张处理训练侧图片；build 核验原图解码指纹，保存768长边预览、六维开放文本标签、教师标识、来源及分组，记录失败，不处理留出侧标签。候选 reviewed=False，不可直接进入现有训练加载器。未新增物体特化规则。
- 本轮实际容器执行 /mnt/data/zd_dev24: python -m unittest discover -s tests -v，3项通过（真实PNG读写、训练/留出隔离、无效答案、原图变更、分组泄漏、禁止覆盖；教师为替身）。git blob 781a742d6060d8750a01dbcaab62c02287c913d7 / c5867e39da9908f2f3a274bddfb853485d696a83。另实际重跑 dev.20–23 独立模块16项通过，哈希与记录一致。
- prepare 完整集成、真实教师推理、语义审核、冻结划分持久化与增量续跑、教师权重指纹、统一界面及真实训练仍未验证或实现；目前只构建未审核候选，不代表学习。单张失败记录后继续，输出可能为空，不能视为训练就绪。main 不变。

## V0.1.8-dev.25
- 新增 scene_audit.screen：六维开放语义候选审核契约，支持证据支持/不确定/矛盾三种判定，记录原因；拒绝相同教师标识、留出侧及不完整审核，绑定候选 JSON 与图片字节 SHA256。任何自动初筛均不授予训练资格。未新增类别特化规则。
- 本轮实际容器执行 cd /mnt/data/zd25 && python -m unittest discover -s tests -v：3项通过，0.003s。git hash-object: scene_audit.py 185f79250d7ee2523be3332a495f2ec2c142979f，test_scene_audit.py 5a87d84b6ed03e9a6aec2854f5f6f0f729536da3。仅审核回调替身与文件字节测试，未测试真实图像或模型。历史测试本轮未重跑，不计入本轮结果。
- 审核器尚未接入真实模型和批处理流程；不同字符串标识不证明模型独立性，需权重指纹及真实运行验证。未实现人工审核签发、冻结划分与增量续跑、真实训练。main 不变。

## V0.1.8-dev.26
- 新增 model_identity：流式计算主模型与视觉投影权重 SHA256，拒绝相同主模型字节的审核者（即使文件名或投影不同）。scene_candidates.prepare 自动记录教师权重身份；scene_audit.screen_local 接入现有本地视觉推理结构化审核接口，输出仍为未批准的初筛。未新增类别特化规则。
- 实际容器 /mnt/data/zd26 执行 python -m unittest discover -s tests -v，3项通过（0.004s）。git hash-object: model_identity.py e9c985e02ee1b845655e465d608d1df61ec2d282，test_model_identity.py 512f7802fe03a9d35488177fcde6625a11648b74。仅小文件指纹测试，未执行真实权重、审核推理或集成测试。此前 dev.25 等测试记录本轮未复核，不作为本轮证据。
- 不同权重字节不证明不同基础模型或独立判断能力；量化变体仍可能同源。教师指纹为构建开始时记录，尚未实现运行期间不可变权重保障。旧候选缺少指纹需重新生成。审核逐条接口尚未批量化，冻结划分及断点续跑未完成。未训练或激活权重，main 不变。

## V0.1.8-dev.27
- scene_snapshot 持久化素材根目录、划分种子、照片及冻结留出分组；scene_candidates.prepare 支持 previous 快照并复用 batch_corpus.split_photos 的冻结留出与近重复隔离逻辑。清单与候选一起写入新快照，不覆盖旧目录。未增加类别特化规则。
- 实际容器 /mnt/data/zd27 执行 python -m unittest discover -s tests -v，3项通过（0.006s）。git hash-object: scene_snapshot.py 63f6a0c604ce4a1b50fa11f191d4e95aa217bb84，test_scene_snapshot.py 03cce9524cff867064a38735e09cb24685bf4367。仅清单单元测试，未执行 prepare 集成及真实模型。dev.26 的历史测试执行证据本轮未核实，不计入本轮结果。
- 增量划分不等于增量推理：当前仍重新生成训练侧候选；断点续跑、批量审核及真实训练未完成。旧快照无清单不能直接继承；冻结分组被去重至空时清单会拒绝后续导入，需集成测试完善。main 不变。

## V0.1.8-dev.28
- 新增模型文件元数据守卫，在教师指纹计算前后、每张训练图处理前及快照发布前检查路径、设备、inode、大小、mtime、ctime；变化时拒绝发布。不是不可变权重锁，无法证明运行时实际加载权重，仍需实机验证。修复开发版版本格式测试。无类别特化或权重激活。
- 实际容器 /mnt/data/zd28 执行 python -m unittest discover -s tests -v，2项通过（0.005s），仅守卫独立测试。源码 blob 212298176a3ff3cdb8442fb1712c0787954e5a29，测试 e1f193b7f97c98a699e50722a04ef35ce81ed9f2。集成及版本测试未执行；断点续跑、批量审核和真实训练仍待完成。main 不变。

## V0.1.8-dev.29
- scene_batch_audit 批量审核候选，SQLite 逐条事务持久化，按候选图像与标签指纹、审核者及策略版本复用结果，失败可重试，中断后继续；batch_local 复用真实本地审核接口，批次只计算一次审核权重指纹，逐条检查教师身份及模型文件守卫。任何初筛仍不批准训练。无类别特化规则。
- 实际容器 /mnt/data/zd29 执行 python -m unittest discover -s tests -v，3项通过（0.053s），使用审核回调替身、文件字节和真实 SQLite，验证中断恢复、修改失效、失败重试及自审拒绝。源码 blob 94003aa23220d246cd143802f94a6d2e5e6f8798，测试 c6b9e0269c27c41a0fbdd8de92d203de79b5a8f4。测试使用 dev.25 的 screen 核心，未执行新 local_reviewer/batch_local 或真实模型。
- 缓存为本地可信数据库，不防恶意篡改；审核初筛不等于独立语义正确性或训练准入。候选生成的断点续跑、有效训练集输出及真实参数训练仍未完成。main 不变。

## V0.1.8-dev.30
- scene_export 将明确批准的候选及独立复核的冻结留出样本发布为训练 JSONL 与图片目录；绑定候选指纹，检查分组、重复像素、留出原图指纹和完整性，拒绝空训练集，原子发布。未增加类别特化规则。
- 实际容器 /mnt/data/zd30 执行 python -m unittest discover -s tests -v：3项通过（0.021s），真实 PNG 与文件读写；源码 blob 3349718405e671deccaae2c1565be0678b134ddd，测试 69368a357db9eb1796f91bcf76c5b6f38fd30a17。使用 dev.25 fingerprint 核心和 dev.22 scene_semantics；未执行完整训练加载器或模型。 
- 当前 approvals 为调用方可信人工复核记录，尚未接入批量审核数据库、身份认证或审批界面，不能称自动训练准入；训练来源指纹与原始图片的重新核验、近重复二次检查、留出标签版本冻结、审批记录持久化仍待完善。图片保留原字节但统一 png 后缀，非 PNG 需修正后缀。真实增量训练、像素分割及旧知识回归本轮未修改。main 不变。

## V0.1.8-dev.31
- Qwen 训练发布前增加实际可训练参数指纹对照，比较基础/父适配器加载后与训练结束的参数字节，拒绝无变化或非有限参数；记录 parameter_evidence。已有父权重加载与历史样本重放约束不变。无类别特化或自动激活。
- 实际容器 /mnt/data/zd31 执行 python -m unittest discover -s tests -v：3项通过（0.932s），真实 PyTorch CPU 小型线性层 SGD 更新、冻结参数变化不计入、非有限拦截。源码 blob 997d425261da8491c9726948cf00be31b726d590，测试 0ee1fab93ed942d0cb5c0ac0294c4b2a236bd492。未执行 Qwen/PEFT 集成、断点恢复或 SDXL 训练；参数变化不代表能力提升。指纹计算逐参数复制到 CPU，实机开销待测。像素分割、生成模型增量训练、旧知识效果回归仍待开发。main 不变。

## V0.1.8-dev.32
- 续训视觉对照改为实际父适配器而非始终与基础模型比较，验证父权重指纹及历史数据/冻结留出继承；新增逐样本控制字段、评分误差退化及按任务/来源组汇总，禁止新增收益掩盖旧能力损失。首次训练仍与基础模型对照。严格零退化为暂定保守门槛，需真实数据校准。仅结构化筛查，不批准激活。无类别特化。
- 实际容器 /mnt/data/zd32 执行 python -m unittest discover -s tests -v，3项通过（0.000s）。git hash-object: regression.py f1555e0b959f658ba21a13990ad0160c69639097，test_regression.py c8bf835db233dd449ddd134c62683f29058e63ce。仅合成对照结果单元测试，未运行完整 vision_validation 或真实模型。历史测试记录本轮未复核。权重实际推理、SAM2、生成模型增量训练和独立语义评估仍待开发。main 不变。

## V0.1.8-dev.33
- 通用像素分割接口：将语义定位多边形转换为连通区域、框与内部点，调用 SAM2 风格 predictor 输出原图尺寸掩码，选择有效候选并合并；接入 Editor/locator 可选 predictor，仍需原有语义复核，不在分割失败时静默回退。无类别特化。
- 实际容器 /mnt/data/zd33 执行 python -m unittest discover -s tests -v，2项通过（0.011s）。git hash-object: segmentation.py a915b3b08a0fd531bf6c2855cc7905f8b7d1152e，test_segmentation.py dee8584733c14707915c25a206cffec721605a68。真实 NumPy/OpenCV，predictor 替身；未执行 SAM2 或 Editor 集成测试。
- 尚未安装、加载或部署 SAM2 权重，默认仍为实验多边形定位；预测评分不能保证边界准确，框点提示可能遗漏细长、遮挡或多语义区域，原图大尺寸内存开销待测。权重推理接入、生成模型增量训练及独立语义验证本轮未修改。main 不变。

## V0.1.8-dev.34
- 新增本地 SAM2 checkpoint 延迟加载接口，接入 Studio 与桌面显式实验参数；分割结束释放 predictor，默认 CPU 避免与生成模型竞争显存，不自动启用。仅使用可信本地权重。无类别特化。
- 本轮实际执行 /mnt/data/zd34 python -m unittest discover -s tests -v，2项通过（0.002s），源码 blob 1281c2cdad4bad7f776c7c2f585460c71b82c0f3，测试 af35c3e99ca84cd037552b69ffc4ecb55144b58a。SAM2 API 使用 mock，未安装真实 SAM2、未下载 checkpoint、未运行桌面集成或实机分割。默认 CPU 是暂定实验策略，硬件自动选择及权重校验部署尚待完善。训练权重实际应用和生成模型增量训练本轮未修改。main 不变。

## V0.1.8-dev.35
- CandidateVision 提供与 Editor worker.chat 兼容的候选评估接口，转换本地 JPEG 与文本为原生多模态输入，调用已有 PEFT runtime 加载基础模型与训练适配器，生成回复，前后校验权重指纹。选择原生推理避免未经验证的 GGUF 转换。仅候选评估接口，不修改默认推理或激活逻辑。无类别特化。
- 本轮实际执行 /mnt/data/zd35 python -m unittest discover -s tests -v，2项通过（0.010s），源码 blob d2c04deb754ee158149591e809b5f5a71bcf8bd5，测试 a8fa58d6f8073a42e962f7d014cc30fc1df981c9。仅真实 JPEG 解码与拒绝远程图像测试；未执行 CandidateVision.chat、Qwen/PEFT 实际权重加载或完整编辑。原生推理未提供 llama.cpp JSON grammar 约束，现有 structured 校验仍会拒绝无效回复；每次 chat 重新加载与哈希成本高，低显存 NF4 推理、候选评估入口、生产权重注册/激活、生成模型增量训练仍待完善。main 不变。

## V0.1.8-dev.36
- SDXL train 增加 --parent，完整轮次重放历史训练样本、冻结留出集，父适配器指纹及基础模型一致性检查；将 Diffusers UNet LoRA 转回 PEFT 后核对键、形状和加载值；实际可训练参数变化证据及输出权重指纹写入元数据。旧候选不覆盖、不自动激活。无类别特化。
- 实际容器 /mnt/data/zd36 执行 python -m unittest discover -s tests -v，1项通过（0.006s），源码 blob e4679b4b06a677851af0b4a0810274c8ff2c2ebc，测试 f61cbc683778094969c58e2c618f55a9c01c1ae3。测试使用真实文件指纹、等价 checkpoint/replay 函数副本及合成文件；未执行 Diffusers/PEFT 加载、完整训练或真实模型。历史旧版本缺少 replay_snapshot 不可直接继承；必须建立新谱系。当前仅文件字节去重，未补齐近重复和来源分组复核；父权重不要求已批准，仅候选训练。main 不变。

## V0.1.8-dev.37
- Studio 支持显式注入 PEFT 候选视觉 worker，桌面实验参数接入完整 Editor 工作流，候选不依赖 GGUF 文件，状态区分 experimental_peft；实验反馈隔离至独立目录，默认不改变正式模型。无类别特化、无自动激活。
- 本轮仅源码审查与 GitHub 提交，未执行本版本测试、真实模型或桌面程序。实验目录隔离也会隔离原生成注册表，候选编辑默认使用基础生成模型；后续应显式绑定对照生成版本。当前候选推理每次加载权重，性能与资源适配待实测；无独立语义验收，不可作为正式权重使用。main 不变。

## V0.1.8-dev.38
- 修复浏览器高质量 AI 编辑强制手动选区：无选区提交 auto_locate:true，已有选区保留手动遮罩，扩图保持原路径。定位和复核通用提示明确覆盖新增内容所需空间，不引入类别规则或新模型。基础手动工具不变。
- 实际 Node VM 测试请求构造片段，自动、手动、扩图三种通过；使用模拟 DOM/请求，未运行完整浏览器、真实定位模型或 Windows 实机。自动定位准确性仍需验证，不改变模型权重或资源策略。main 不变。

## V0.1.8-dev.39
- 学习入口 intake.ingest：任意混合平面目录或子目录，SQLite 批次与来源记录、跨批次解码像素精确去重、逐图解码、384px 审核缩略图、损坏及过小图片记录。原图不复制、不修改；导入不等于训练准入，不强制题材分类或拍摄场次划分。
- 实际容器 /mnt/data/zd39 执行 python -m unittest discover -s tests -v，2项通过（0.138s），真实 PNG、SQLite、等价 corpus.decode 片段；源码 blob 35f8bdff0655a5b09a450a864add6a6d3df2b5f8，测试 8a007ffc282e0f08382b7ba093e2043bd807b85e。未执行 RAW、500张压力测试或完整仓库测试。
- 仅精确去重；近重复、原图移动后的重新绑定、导入断点恢复、语义标注和训练准入待接入。暂用384px缩略图仅供审核，不用于替代训练原图。无新模型、无类别硬编码、无自动激活。main 不变。

## V0.1.8-dev.40
- 用户调整阶段01范围：近重复素材筛选、导入断点、移动关联暂缓；500张压力测试由用户部署后进行。训练/留出隔离及训练检查点不取消。
- 阶段02：photo_labels 开放式主标签、附加标签及六维场景证据，注册共享视觉任务；batch_labels 逐图调用现有视觉模型，核对原图摘要，按模型身份保存未审核预测，重复调用复用记录。无新模型、无固定题材列表、无自动训练准入或激活。
- 实际容器 /mnt/data/zd40 执行 python -m unittest discover -s tests -v，3项通过（0.163s）；真实 PNG/SQLite，模拟预测回调，不是实际视觉推理。对应 blob 87699cf03b11c4cf0d7c1caff1581d9ccd1e0121、f8b4fc8cddfdd9a2e10f5d585545159879513dab、824728fdbb7030cbdec5277e2e53514be2242fbc。dev39 原测试复跑2项通过。共享任务注册及真实模型调用未执行集成测试；当前 local 接口仅支持 GGUF worker 身份，PEFT 接入、人工审核、训练数据发布后续完成。main 不变。

## V0.1.8-dev.41
- 阶段03后端：label_review 提供动态题材分组、待确认筛选、分页、缩略图读取、单张/批量字段确认和纠正。保存原始预测、修订版本、明确审核字段；批量事务及版本冲突校验。未审核的其他语义字段不得作为人工确认监督。无固定类别、新模型或自动训练准入。
- 容器 /mnt/data/zd41 实际执行 python -m unittest discover -s tests -v，5项通过（0.228s），其中新增2项、阶段02复跑3项；真实 PNG、SQLite、模拟模型回调。新增源码 blob 5c3109105d98e6b4d461b8a39b19abcad6eb2c1f，测试 7b75e52550d6f4afde02ad30f0c09013d0eea986。未执行完整仓库测试、实际模型推理或压力测试。
- 默认分页48、单次审核最多500；待确认筛选按主要题材与附加标签，不代表六维场景字段全部审核。HTTP及统一界面尚未接入；训练数据导出需按字段监督，不能把部分审核当全量标签。main不变。

## V0.1.8-dev.42
- 阶段04第一部分：feedback_export 将明确人工确认字段导出为独立视觉监督任务，保留原图指纹、模型及审核版本；拒绝未审核、原图变化、同组跨划分及 dHash 近重复跨划分。原始图片以无损 PNG 快照保存。注册字段任务供现有视觉训练加载器使用；未审核字段不参与监督。
- 容器 /mnt/data/zd42 实际执行 python -m unittest discover -s tests -v，6项通过（0.295s），新增1项，复跑阶段02/03共5项；真实 PNG/SQLite、模拟预测。源码 blob 71b3c150c79db8949f21943dd2dfab25abd3b75a，测试 2d89a2fdd63b16acbf5407ad6603daa5d6d18c44。Pillow getdata 弃用警告；共享任务注册及完整训练加载器尚未集成测试。
- 当前需要显式独立分组与划分，自动划分、冻结留出及历史反馈继承、生成重建数据接入待完成；无真实训练、无自动激活、无新增模型或题材硬编码。main不变。

## V0.1.8-dev.43
- 阶段04补齐初版 learning_corpus.prepare：已审核照片自动按近重复聚类划分，首批约20%分组留出，后续冻结留出、复制并校验历史快照、新素材增量加入；同一划分同时生成视觉字段监督与现有 write_samples 遮罩重建数据。未审核照片不进入本入口。无新模型、无类别硬编码、无自动激活。
- 实际容器 /mnt/data/zd43 执行 python -m unittest discover -s tests -v：7项通过，0.443秒。真实 PNG、SQLite、模拟模型回调、上游 corpus.decode 与 batch_corpus 三个相关函数片段；非完整仓库测试。源码 blob d904da9d22effd0ed49136935b1255e9881620a6，测试 94a0d47559081e0df8f6a5bbda1983b1047725b6。Pillow 弃用与 SQLite ResourceWarning 待处理。
- 限制：平面混合目录的近重复聚类仅临时划分，不保证真实拍摄场次独立，不能用于正式泛化验收。历史照片新增或纠正字段当前记录跳过，需新训练谱系或完善替代监督策略；快照完整复制增加磁盘占用；重建监督不等于真实去物/添加配对。训练加载器和实机尚未验证。main不变。

## V0.1.8-dev.44
- 阶段05初版 learning_run：校验阶段04快照、基础权重文件存在性、双训练数据入口，顺序启动现有视觉与生成训练子进程，复用各自硬件自适应策略；保持完整轮次和语料分辨率，不自动降低，NF4 显式选项，支持父权重参数。候选记录须包含参数证据，不自动激活。
- 容器 /mnt/data/zd44 实际运行新增4项测试通过（0.013s），使用模拟子进程和占位权重文件，非真实模型训练。源码 blob c2e6bb2c2c9b6e5d54cacb30990541c0893cb546，测试 fbee86fc7526b2d0c2467f8aea659ca18c422810。
- 待完善：NF4 自动策略选择、完整权重预检、梯度累积、跨子进程恢复及实机资源验证。当前入口失败后保留输出，不能直接以同目录重启；现有单模型检查点仍保留。1024语料明确拒绝，不降分辨率。main不变。

## V0.1.8-dev.45
- 阶段05补充：视觉自适应策略在常规CUDA策略耗尽时尝试通过内核检查的NF4，再考虑CPU；两训练器采用微批次梯度累积，尾批不丢失，检查点以优化器更新次数计；双任务入口保存任务指纹并支持显式恢复、校验已完成候选权重。默认累积4，可配置，未实现按硬件动态改变有效批次。
- 实际容器仅测试 accumulation.py（blob 606054ac8e797baca2a447f7a53320268d4665c0）：尾批、更新计数、CPU真实梯度等价三项断言通过。完整训练器、NF4、任务恢复未运行验证。dev44模拟测试需要更新候选权重文件及指纹。量化策略切换后旧检查点身份可能不匹配，需后续处理；不允许静默覆盖。未做并发任务锁。main不变。

## V0.1.8-dev.46 — 统一研发基线与阶段05回归
- 核查 feature/learning-core 最新 dev45，旧 dev/v0.1-integration 与 feature/local-quality-editor 分别落后66、64次提交，均无独有提交，不重复合并。沿用已有通用架构、素材、监督、分割、训练、注册与编辑模块。main 不变。
- learning_run 原子发布任务清单，并在每个训练阶段启动前复核语料、基础权重及父权重指纹，阻止阶段之间输入变化。新增可复跑阶段05测试，替换过时的 test_learning_run 测试。
- 实际容器 /mnt/data/zd47 执行 python -m unittest discover -s tests -v，15项通过，0.868秒。真实 CPU PyTorch 小型网络及 Safetensors 检查点、模拟子进程和硬件资源；隔离目录 corpus/batch_corpus 为片段，非完整仓库。源码 blob fba6178fb56c5daf0b65532fe9d138b262109037；测试 blob ed725b09ba90b49f25887301e0f594b85790f7db、0d11f183e9bc208f806717db187cb7c4bf8c9811。CUDA、diffusers、peft、transformers、accelerate、bitsandbytes 不可用，真实模型及整库测试未执行。
- 仍待：NF4与非量化检查点策略兼容、任务并发锁、未审核照片的重建训练准入、历史纠正标签谱系、独立语义验证、视觉注册及统一界面；不标记阶段05验收。无类别特化、无自动激活。

## V0.1.8-dev.47
- 阶段04：复用现有 intake/label_review/write_samples，未审核有效照片可进入遮罩重建数据，不生成未审核视觉监督；首次留出按已审核近重复分组选择，历史留出不变。训练侧新增审核字段追加，保留旧行；冲突纠正明确拒绝续训，需新视觉谱系，尚未实现自动替代旧监督。无类别特化或自动激活。
- 实际容器 /mnt/data/zd48 执行 python -m unittest discover -s tests -v，10项通过（1.463秒），新增3项及复跑7项。真实 PNG、SQLite、模拟预测，batch_corpus/corpus 为等价片段；Pillow 弃用及 SQLite ResourceWarning 仍存在。源码 blob 1b3ad2ee939b1238e0441857e62dc4443df6ea57，测试 blob 2ef4264b7328cac357fc70be655725ab5c1c5096。
- 首次双模型训练仍需两个已审核分组；独立自动语义审核准入、历史纠正谱系、完整加载器及真实训练未完成。main不变。

## V0.1.8-dev.48
- 训练侧历史字段纠正写入新快照，保留原快照和前后监督审计记录；视觉父权重重放检查允许同图同字段的纠正链，禁止缺失其他历史样本或更改冻结留出。视觉训练调用已接入，尚未运行完整模型训练。自动独立语义准入仍待整合。
- 实际容器 zd49: 10项测试通过（1.280s），首次因本地旧 replay 模块缺少 snapshot 失败，补齐后通过；zd47 阶段05隔离测试复跑15项通过（0.922s）。真实PNG/SQLite及小型CPU网络、模拟预测和硬件/子进程，不是完整仓库或CUDA测试。纠正链多轮、账本完整性、量化检查点兼容仍待验证。

## V0.1.8-dev.49
- 量化恢复策略：读取真实 safetensors 检查点策略，已有 NF4 检查点固定 NF4；非量化检查点禁止切换 NF4，仍可尝试非量化资源策略。保留原检查点，未实现跨量化迁移。视觉验证同步采用纠正重放检查，并将纠正账本纳入数据指纹。
- /mnt/data/zd50 实际运行 unittest 26项通过，2.036秒；新增真实小型CPU网络检查点策略测试（NF4仅元数据模拟），其余为历史隔离测试，部分依赖为等价片段。完整训练器调用及真实CUDA/NF4未测试。自动独立审核准入、多轮纠正测试仍待完成。

## V0.1.8-dev.50
- 扩展历史纠正测试：同一照片连续两轮纠正，原始及中间父谱系均可重放，冻结留出不变，历史有效样本数不变，账本前后相接。zd50 隔离测试26项全部通过，2.250秒；真实PNG/SQLite，模拟预测及硬件，不代表完整模型训练。

## V0.1.8-dev.51
- 自动审核准入：复用现有视觉模型和结构化审核，独立权重身份、逐字段证据，人工优先，不确定或矛盾不准入；自动审核记录单独标记，首次可无人工生成暂定训练/留出集，不能作为独立实机验收。视觉加载器增加自动证据及原图校验（尚未运行该加载器）。
- zd51 隔离测试27项通过，2.376秒；新增无人工准入及同权重拒绝测试。真实PNG/SQLite、模拟预测/审核；部分依赖为片段。尚未实测两个本地模型及完整训练器调用，自动审核需两个不同主权重，统一入口尚待接入。main不变。

## V0.1.8-dev.52
- 新建 prepare_and_run 统一软件入口：已导入数据库→自动审核/数据快照→视觉加载器校验→双模型顺序训练调度。新增真实PNG/SQLite到调度集成测试，检查视觉数据、生成样本文件、调用顺序、篡改拦截。
- zd51 实际运行28项通过（2.585秒）；使用远端 load_dataset 函数原文及相关语义注册片段，部分依赖为片段，模型预测、审核及训练子进程模拟。未运行完整训练器、生成 read_pair 或真实 CUDA；仍需阶段06/07验证。统一UI及本地模型生命周期管理待后续。main不变。

## V0.1.8-dev.53
- 阶段06：视觉SFT梯度累积按有效助手token加权，与留出损失口径一致；单微批次显存占用，冻结参数不更新，拒绝无监督token。训练入口复用新fit，recipe 3，旧recipe检查点不兼容且不覆盖。
- zd53 实际 unittest 30项通过（2.478秒），新增2项真实CPU小型因果分类网络梯度/权重/检查点测试，与直接加权参考更新比较。测试环境无 transformers/peft/diffusers；历史部分依赖为片段，未执行完整Qwen模型或CUDA，不能标记阶段06验收。

## V0.1.8-dev.54
- 阶段06：提取多模态输入与助手监督校验，检查图像数量/网格/像素张量、提示与完整对话前缀及图像一致性、监督后缀JSON回译、上下文预算；仅助手后缀参与损失。保留原入口导入兼容。
- zd54 实际 unittest 31项通过（2.766秒）；新增真实PNG/PyTorch张量及模拟processor测试，覆盖正常双图、错误答案、前缀、像素、网格及超预算。历史部分依赖为片段，未运行真实Qwen processor或模型；需实机验证。SQLite ResourceWarning仍存在。

## V0.1.8-dev.55
- 阶段06：训练前父适配器与实际加载参数逐张量核对，保存后与内存参数核对，记录继承/序列化证据及优化器步数。PEFT调用尚未实测。
- zd55 实际 unittest 32项通过（3.006秒）；新增真实CPU低秩矩阵两轮训练及Safetensors校验。首次测试因覆盖同一文件导致mmap旧张量变化而失败，复制旧张量后通过。历史部分依赖为片段，未执行完整Qwen/PEFT/CUDA。SQLite警告仍存在。

## V0.1.8-dev.56
- 阶段06：训练前后同一留出集语义参考答案一致率诊断，按任务和自动/人工来源分开统计，记录改善及退步，接入现有成对评估报告；不将文本一致率当作视觉正确性或泛化验收，不改变激活门槛。
- /mnt/data/zd56 实际 unittest 33项通过（3.534秒）；新增模拟回答对照测试。历史部分依赖为片段，完整评估CLI、Qwen/PEFT/CUDA仍未执行；真实模型训练及语义泛化验收待实机。SQLite及Pillow警告仍存在。

## V0.1.8-dev.57
- 阶段07：提取现有SDXL遮罩epsilon训练目标，校验潜变量、二值遮罩及预测形状，保留原损失计算，接入训练器。未改变优化配方。
- /mnt/data/zd57 独立执行2项新增测试通过（1.122秒），真实CPU卷积低秩网络梯度和遮罩损失参考值；调度器模拟。未执行完整训练器或历史回归套件，未实测SDXL/CUDA。
