# 执行记录与限制

- 实际检查并阅读 PROJECT_PLAN_zh.md 与课程 PDF 的第 119–125、131 页；关键课程页文本已保存在本目录。
- 系统默认 Python 3.9.6 未修改。旧项目 `.venv` 仅用于最初诊断。
- 最初下载 uv 的提权请求被拒绝；用户随后要求建立 Conda 环境，因此改用已有 Miniconda，实际创建项目内 `.conda`（osx-arm64，Python 3.12.16）。
- 沙箱内网络 DNS、sysctl、MPS 和 swap 查询受限。Conda 安装、依赖安装、公开仓库/数据/权重下载与 MPS 训练均通过对应获准的沙箱外命令执行。未通过替代下载渠道绕过拒绝。
- 新 Python/PyTorch 环境在沙箱内 MPS=False，在沙箱外 MPS=True 且反向传播成功。该对照支持进程访问限制解释；未在沙箱外测试旧 PyTorch，因此不能断言升级解决了 MPS 问题。
- 官方 224 NPZ 下载及首次加载耗时见 download_timing.json；权重下载/加载时间、精确仓库 snapshot 与 SHA256 见 pretrained_weights.json。它们不计入训练墙钟。
- 早期沙箱内 prefetch 和 PCA 内存监控失败保留于 failures.jsonl。随后在获准进程中成功完成。Monitor 已将不可读取的 swap 记录为 unavailable，防止诊断权限阻塞正常工作。
- NumPy 在 M4 上发出 matmul 浮点警告。未直接屏蔽：PCA 参数、概率均有限；用 float64 非 BLAS einsum 重建全部验证图像的选定投影、标准化、logits 和概率。全部预测类别一致，概率最大误差约 1.1e-5，详见 pca_numerical_check.json。单次 float32 求和误差阈值过严的探索性检查未通过，随后改用高精度完整管线核验，未重新选择数据或超参数。
- 全部模型只使用锁定的 Pilot training 与 validation。原始 test 图像仅供完整性哈希、跨尺寸索引核验和分组；按预定规则移入 train/val 的记录以清理后身份使用。仍留在清理后 test 的记录不进入模型训练、验证或预测。
- 不启动正式三种子、50% 预算正式训练、bootstrap 或 test 性能评价。
