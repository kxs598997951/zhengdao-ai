# V0.1.7 → V0.1.8-dev.108 实机测试增量包
目标提交 f4614addc4e615091f1d920e855e18235c544d85；基准 36f1d1c970eb954b418ee115f6e6b22e1fec7f12。不是正式交付版。
包含 193 个新增或修改源码文件，另有 10 个旧文件需手工清理。不要直接在增量包目录启动。
1. 关闭客户端及训练任务，备份原项目源码和个人数据。确认原版本是 V0.1.7；若不确定或有自定义源码，先核对 UPDATE_MANIFEST.json，勿盲目覆盖。
2. 解压，将包内源码文件及目录合并复制到原项目根目录（例如 F:\zhengdao-ai-main），同名源码覆盖。保留 .venv、.bootstrap、models、logs、个人数据、配置和下载断点。不要使用镜像同步或删除原项目。
3. 仅清理以下旧文件（先备份；如果不存在则跳过）：
- tests/browser-tools.cjs
- tests/browser.cjs
- tests/check-browser.sh
- tests/check-full-browser.sh
- tests/check_quality_browser.py
- tests/full-browser.cjs
- tests/quality-browser.cjs
- zhengdao/web/app.js
- zhengdao/web/index.html
- zhengdao/web/style.css
4. 在原目录确认 zhengdao/__init__.py 为 0.1.8-dev.108，双击 启动正道的光AI.cmd。需要训练资产时，在原目录 PowerShell 执行：
```powershell
& .\.venv\Scripts\python.exe scripts/bootstrap.py --training-assets --prepare-only
& .\.venv\Scripts\python.exe scripts/bootstrap.py --training-assets --offline
```
若虚拟环境不可用先用统一启动入口修复。若硬件自检未选 SDXL，不能认为生成训练资产齐备。
5. 实机验收：启动、真实模型加载、高清图像编辑与保护像素、两批素材真实视觉及生成训练、参数变化、权重重载及继承、独立泛化评估、审批及回滚。先小批验证再扩大至500张。
云端历史记录：246项断言通过、1项依赖跳过、1批进程退出超时，非完整当前版本回归。dev108训练测试本轮再次跳过（Diffusers/PEFT缺失），CLI/真实LaMa及全量回归未完成，列入本地验证。可先运行 `python -m unittest discover -s tests -p "test_*.py"`（使用项目虚拟环境）；保留完整日志，若卡住记录最后一项。不能将模拟训练视为真实验收。
