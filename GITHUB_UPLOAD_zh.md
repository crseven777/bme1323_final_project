# GitHub 上传说明

仓库根目录应选择 `dermamnist_benchmark/`。默认上传源代码、配置、测试、主要实验记录和最终验收报告；本地环境、数据、权重、迁移包、代码检查产物、旧版验收记录及 Ubuntu 迁移说明不上传。实验记录和预测文件会随仓库的公开程度一同对外可见，上传前请检查其中是否有不希望分享的信息。

数据集和模型权重需要按 README 及本地保留的 Ubuntu 操作说明另行获取；不包含 checkpoint 的仓库无法直接恢复现有训练，也无法单独完整复现所有验收。请自行确认数据和预训练权重的使用许可。

在 GitHub 创建空仓库后，在项目目录执行（将地址替换为自己的仓库地址）：

```bash
cd /home/wll/bme1323/dermamnist_benchmark
git init -b main
git add .
git status
git diff --cached --stat
git commit -m "Add DermaMNIST benchmark project"
git remote add origin https://github.com/用户名/仓库名.git
git push -u origin main
```

首次提交前请检查 `git status` 和暂存文件内容；GitHub 可能要求登录或配置 Git 凭据。若目标仓库已有内容，先检查远端历史，避免直接覆盖。`.gitignore` 不会自动移除此前已纳入 Git 的文件。
