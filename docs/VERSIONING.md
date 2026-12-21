# 版本维护约定

- 唯一运行时版本源：zhengdao/__init__.py 中的 __version__，采用 MAJOR.MINOR.PATCH。
- feature/learning-core 每次研发更新提交均须递增版本号，并在同一提交更新 README 当前版本及 CHANGELOG.md。普通修复或研发迭代递增 PATCH，例如 0.1.1 → 0.1.2；较大功能阶段可递增 MINOR，重大兼容性变化才考虑 MAJOR。未正式交付前保留 0.x。
- 更新日志列明实际变更、已执行测试及仍未验收事项。不同代码提交不能复用同一版本号；不为改版本号而单独制造重复发布。
- 工作台通过服务端渲染当前版本，状态 API、启动日志和服务器标识从同一运行时值读取；无需独立手改界面版本。
- 本地可用 python -c "import zhengdao; print(zhengdao.__version__)" 查看，无需加载模型。GitHub 默认 main 下载最新版，研发分支同步同一提交；查看 README 或 CHANGELOG。
- 更新本地仓库后重启工作台，才会显示新版本。版本号不证明模型质量或兼容性。
- 此为提交维护约定，尚未部署自动强制版本递增的 CI；不修改历史，不创建未验证的正式 Release。

