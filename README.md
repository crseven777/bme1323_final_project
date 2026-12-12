# DermaMNIST 皮肤病图像分类基准

本项目针对 DermaMNIST 七分类任务，比较传统机器学习、卷积神经网络和 Transformer 模型的分类表现与计算成本。项目包含数据审计、训练、验证、测试及统计分析代码，是 BME1323 课程实验的一部分。

## 实验内容

- **基线模型**：PCA + 多项逻辑回归、ResNet18。
- **Transformer 模型**：DeiT-Tiny、Swin-T。
- **评估方式**：以经过校正的病灶组为分析单位，使用验证集病灶 Macro-F1 选择模型；最终在测试集上评估，并进行配对 Bootstrap 分析。
- **稳健性实验**：使用固定的 50% 病灶训练子集，比较 ResNet18 和 DeiT-Tiny。

正式实验配置见 [configs/main.yaml](configs/main.yaml)。深度模型的完整训练使用三个随机种子；50% 子集实验使用一个种子。实验设计和背景见 [PROJECT_PLAN_zh.md](PROJECT_PLAN_zh.md)。

## 实验结果与进度

当前项目记录显示，PCA、三个深度模型、50% 子集实验以及最终测试和统计阶段均已完成。具体进度以 [outputs/main/stage_status.json](outputs/main/stage_status.json) 为准。

- [中文实验报告](outputs/main/main_report_zh.md)
- [英文实验摘要](outputs/main/experiment_summary_en.md)
- [最终指标汇总](outputs/main/final_metrics_summary.csv)
- [最终结果图表](outputs/main/figures/final/)
- [PCA 验证报告](outputs/main/PCA_LogReg_report_zh.md)

Pilot 实验用于前期可行性检查和模型选择；其验证结果不应视为独立测试结果。正式实验同样需要结合报告中的数据划分、局限性和统计结果解读。

## 仓库内容

```text
configs/                 实验配置和预训练权重版本
src/                     数据处理、训练、评估和报告代码
scripts/                 Ubuntu 环境安装与分阶段运行脚本
tests/                   正式实验相关测试
outputs/                 审计记录、实验结果和报告
run_pilot.py             Pilot 实验入口
run_main.py              正式实验入口
transfer.py              跨系统迁移包工具
```

按照 [.gitignore](.gitignore)，数据集、本地环境、模型权重、checkpoint 和迁移包不随仓库上传。因此，仅克隆仓库不能直接恢复已有训练，也不能保证完整复现所有结果；需要另外获取对应数据和权重。上传或公开仓库前，也请检查 `outputs/` 中的记录和预测文件是否适合分享。

## Ubuntu 环境准备

正式深度模型训练配置针对 Ubuntu 和 NVIDIA RTX 4060。需要先安装 Conda、NVIDIA 驱动，并确认 `nvidia-smi` 可用。在项目根目录运行：

```bash
bash scripts/setup_ubuntu.sh
conda activate "$PWD/.conda-ubuntu"
```

安装脚本会创建 Python 3.12 环境，安装固定版本的依赖并检查 CUDA；不会启动训练。单独检查环境可运行：

```bash
python -m pip check
python run_main.py environment --require-cuda
```

预训练权重版本记录在 [configs/pretrained_revisions.json](configs/pretrained_revisions.json)。准备数据与权重：

```bash
python run_main.py prepare-data --download
python run_main.py prepare-weights
python run_main.py prepare-subset
python run_main.py status
```

数据准备会核对锁定清单及数据完整性。首次下载需要网络；请遵守数据集和预训练权重各自的使用许可。已有数据时可以省略 `--download`。正式实验使用锁定的清单和已有阶段记录；若缺少必要的历史文件或 checkpoint，命令可能无法直接继续或复现已有实验。

## 运行正式实验

每条命令只启动一个模型阶段，完成后验证并退出，不会自动启动下一阶段。以下为完整训练阶段的命令，按实验顺序分别执行：

```bash
bash scripts/run_stage.sh ResNet18 full
bash scripts/run_stage.sh DeiT-Tiny full
bash scripts/run_stage.sh Swin-T full
```

50% 训练子集实验分别运行：

```bash
bash scripts/run_stage.sh ResNet18 half
bash scripts/run_stage.sh DeiT-Tiny half
```

各阶段受实验状态和协议约束；已有完成记录时，请先检查 `python run_main.py status`，不要直接覆盖结果。训练中断后，保留原配置和 checkpoint，再运行对应阶段命令可尝试恢复。更多命令和参数可通过 `python run_main.py --help` 查看。

所有训练阶段完成后，最终测试需要单独启动：

```bash
bash scripts/run_test.sh --authorize-test
```

PCA 阶段使用 CPU；历史结果由 Mac 环境生成。深度模型正式训练要求 CUDA，不能用 CPU smoke test 替代。不同设备和环境也不保证逐位复现。

## Pilot 实验

Pilot 入口提供环境检查、数据审计、PCA、smoke test、模型训练及报告等命令：

```bash
python run_pilot.py --help
```

Pilot 配置见 [configs/pilot.yaml](configs/pilot.yaml)，结果位于 `outputs/pilot/`。Pilot 与正式实验使用不同的训练规模和流程，请分别解读。
