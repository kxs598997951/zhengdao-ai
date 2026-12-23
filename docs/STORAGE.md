# 统一项目存储（阶段12 P0-3）

新安装默认将学习数据放到项目目录的 local-data，复用原有 models、.venv、.bootstrap、logs。假设项目在 F:\ZhengdaoAI：

- local-data/learning/photos.sqlite3：素材索引和审核。
- local-data/learning/jobs/<任务>/corpus：独立训练快照。
- local-data/learning/jobs/<任务>/output：候选、独立检查点、发布记录与状态。
- local-data/learning/jobs/<任务>/train.log：训练日志。
- local-data/learning/evaluations：独立评估及证据。
- local-data/accepted、style.sqlite、模型注册表：个人样本、参考和版本记录。
- models：基础模型、运行包、下载队列与下载断点。
- .bootstrap/cache、.bootstrap/temp/model-stages：缓存和临时模型卸载/潜变量数据；成功或正常处理异常后清理任务临时目录。
- .venv、.bootstrap/python：已有运行环境，保留。
- logs：启动日志。

原始照片仍在用户指定的素材目录，索引记录原路径，不自动批量复制或删除。

## 兼容及位置选择

旧版默认用户主目录 .zhengdao-ai。项目内旧 .zhengdao-ai 或用户主目录旧 .zhengdao-ai 仅有一处存在数据时原地复用，避免因任务请求、权重和评估记录中绝对路径变化导致历史失效。多个位置都有数据则拒绝自动合并，要求明确选择。不自动迁移旧目录、不覆盖权重、不清除下载断点。新数据默认在项目盘；旧目录可能仍位于系统盘，启动时明确提示。

显式选择：启动器或原生客户端参数 --personal-dir，或环境变量 ZHENGDAO_DATA_DIR；参数优先。选择新目录并不等于迁移原有数据。禁止将数据目录设置成模型、环境、缓存、日志目录或其父目录/子目录。使用指定外部目录时训练/评估仍沿用相同目录结构。--models 指定的模型目录由启动器统一解析并传递给客户端，禁止与程序及数据目录重叠。直接启动训练或评估子进程也初始化项目缓存。

学习中心“存储位置”显示实际目录及所在磁盘剩余空间。缓存配置仅影响本应用及子进程，不修改机器或用户级环境变量。不保证第三方 GPU 驱动及操作系统不会写入系统盘。基础权重及持久化候选不得作为缓存清理。程序被强制终止后可能存在残留临时文件，当前不自动清理其他进程可能正在使用的目录。

## 原地更新

更新时只覆盖程序代码、脚本和文档。保留 local-data、旧 .zhengdao-ai、models（包括 .part）、.venv、.bootstrap、logs、config.local.json、用户指定的外部数据目录。不要直接搬动含有绝对路径引用的已训练项目，迁移历史任务和注册表需独立验证。

## 源码包保护更新（dev.127）

关闭客户端及全部训练/评估进程。下载本分支指定提交的可信 GitHub 源码 ZIP（非模型安装包）。将新版 scripts/apply-update.py 解压到临时位置，使用现有项目的 Python 执行：

```powershell
& 'F:\ZhengdaoAI\.venv\Scripts\python.exe' 'F:\Downloads\apply-update.py' 'F:\Downloads\zhengdao-ai-source.zip' 'F:\ZhengdaoAI'
```

默认仅预览。确认目录和变更列表，再追加 `--apply`。工具按代码路径白名单处理，不复制 ZIP 根目录本身，不删除未列入源码的文件，不允许降级。被替换的原代码备份到 `.bootstrap/update-backups`。正常写入异常时尝试回退本次已覆盖代码；不保证断电、强杀或磁盘彻底故障时的事务回退，不替代备份。路径均按实际项目修改。工具须使用可信官方仓库源码 ZIP，不校验签名，不会自动检查 GUI 已退出。
