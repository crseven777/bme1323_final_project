# BME1323 DermaMNIST 独立最终验收报告

- **验收日期**：2026-12-10
- **审查项目路径**：`/home/wll/bme1323/dermamnist_benchmark`
- **验收产物目录**：[outputs/acceptance_gemini_final/](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/)
  - 结构化验收结果：[acceptance_results.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/acceptance_results.json)
  - 独立核验脚本（A–D 节）：[verify_all.py](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/verify_all.py) → [verify_all_output.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/verify_all_output.json)
  - 独立回归脚本（E 节）：[verify_section_e.py](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/verify_section_e.py) → [verify_section_e_output.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/verify_section_e_output.json)
- **操作边界遵守声明**：全程只读审查原有文件，未修改任何源码、配置、数据清单、checkpoint、预测、正式报告或 `stage_status.json`，未安装或升级依赖，未重训模型、未重拟合 PCA、未重新执行真实 test 推理或覆盖正式报告。所有回归与夹具验证均在系统临时目录 `/tmp` 中隔离完成。

---

## 一、四项核心结论

| 验收问题 | 结论 | 关键证据摘要 |
| :--- | :---: | :--- |
| **1. 实验代码与工程流程是否通过？** | **通过** | 7 阶段流程完整打通，无占位逻辑；v2 验收修复清单逐项核实通过（20 项安全单测 + 4 项 `/tmp` 隔离回归 + 3 份 Shell 脚本 `bash -n` 全部退出码 0）。仅发现 2 项不影响科学有效性的低级别工程瑕疵（测试完成后运行全量 `pytest` 有 1 条旧前置假设失败；`test_statistics` 缺 `started_at`/`completed_at`）。 |
| **2. 正式训练及最终测试是否有充分完成证据？** | **通过**（附证据边界说明） | 正式 PCA（9 组候选）、9 次主深度实验（3 模型 × 3 种子）及 2 次 50% 稳健性实验均在实机产物中核验完成：全部 11 次深度训练历史逐轮重放 cosine LR（最大误差 `8.21e-17`）、`patience=5` 早停与最佳 epoch 100% 一致，均在 `NVIDIA GeForce RTX 4060 Laptop GPU`（CUDA 12.6, FP32, AMP=False, TF32=False）运行且显存峰值为正；`protocol_lock.json` → 11 个 `best.pt`/`result.json` → `test_checkpoint_lock.json` → 12 个 `test/*/complete.json` → `final_report_artifacts.json` 哈希链 100% 自洽。**边界说明**：本地文件时间戳与日志顺序自洽，仅作辅助证据；在无外部不可篡改时间戳服务的情况下，**现有证据不足以在密码学意义上绝对证明此前从未删除并重跑过测试**，但未发现任何测试后选优或篡改迹象。 |
| **3. 数据隔离、指标和统计结论是否通过？** | **通过** | 确认使用官方原生 224×224 数据（非 28px 放大）；独立重放 10,015 行元数据连接、并查集去重与 `train > val > test` 优先级划分 100% 一致，三集合病灶交集全为 0；50% 子集重放 100% 一致；不调用项目指标/统计代码，独立复算全部 24 组测试指标、168 行逐类指标、24 个混淆矩阵、种子均值/样本 SD（`ddof=1`）及 2,000 次病灶级类内分层配对 bootstrap（含原始抽样矩阵），最大误差 `≤ 2.98e-16`（病灶概率均值重算差 `9.00e-8` 为 `float32` vs `float64` 精度差，argmax 100% 一致）；主效应 CI 跨零的保守结论表述准确。 |
| **4. 当前材料是否足以用于课程交付，具体还缺什么？** | **不通过**（工程底座**通过**，论文与展示材料**不通过**） | **必须分开判断**：① **实验工程与数据/统计底座已达到交付标准**；② **最终课程提交材料尚未完成**。工作区内缺少原始课程 PPT PDF（仅有提取文本摘录 [course_requirements_119-125.txt](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/course_requirements_119-125.txt) 和 [course_requirements_131.txt](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/course_requirements_131.txt)）。对照摘录，当前缺失：**会议论文格式 Final Project Report（40%）**、**8 分钟展示幻灯片与讲稿（50%）**、**正式 ≤4 页 Proposal 文档（10%，如尚未在别处提交）**；另需修复图 7 标签遮挡、更新 `README.md`/`UBUNTU_RUNBOOK_zh.md` 过时状态并补充成本口径细节。 |

---

## 二、历史文档与当前实际产物的矛盾核对

| 文件与位置 | 文档描述（历史状态） | 当前实际产物状态 |
| :--- | :--- | :--- |
| [README.md](file:///home/wll/bme1323/dermamnist_benchmark/README.md#L5) | `Formal PCA has completed on Mac CPU; the CUDA training stages await execution on Ubuntu.` | 全部 7 阶段（含 9 次主深度训练、2 次 50% 稳健性及最终 test/统计）均已在 Ubuntu RTX 4060 完成。 |
| [UBUNTU_RUNBOOK_zh.md](file:///home/wll/bme1323/dermamnist_benchmark/UBUNTU_RUNBOOK_zh.md#L3) | `正式 PCA 已在 Mac CPU 完成并保留，深度主实验、50% 稳健性及 test 当前均未执行。` | 同上，反映迁移前状态，未随 Ubuntu 执行完成同步更新。 |
| [PROJECT_PLAN_zh.md](file:///home/wll/bme1323/dermamnist_benchmark/PROJECT_PLAN_zh.md#L228) | `当前交付为研究与执行方案，尚未下载新数据、安装新环境或运行新项目训练……` | 属于 2026-12-08 历史立项方案文档，属合理历史记录，引用时不应误当当前进度。 |
| [outputs/acceptance_gemini_v2/acceptance_report_zh.md](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_v2/acceptance_report_zh.md#L14-L24) | 反映 Mac 迁移前、v2 修复前的旧代码与未执行 Ubuntu 训练状态。 | 修复已落实且 Ubuntu 训练与测试均已完成。 |

---

## 三、分维度详细验收证据

### A. 数据来源与泄漏（通过）

1. **官方原生 224×224 验证**：[data/dermamnist_224.npz](file:///home/wll/bme1323/dermamnist_benchmark/data/dermamnist_224.npz) 的 MD5 为 `8974907d8e169bef5f5b96bc506ae45d`，与 `medmnist.INFO['dermamnist']['MD5_224']` 一致；SHA256 与 [protocol_lock.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/protocol_lock.json#L122) 一致；三数组形状为 `(7007/1003/2005, 224, 224, 3)` `uint8`。独立抽检 50 张训练图与 `dermamnist_original.npz`（28×28）双线性放大至 224×224 对比，RMSE 最小 `4.02`、均值 `7.91`（0–255 刻度），确证为原生高分辨率数据而非 28px 放大。
2. **元数据映射、去重与划分重放**：4 份外部审计元数据 SHA256 全部匹配锁文件。独立重放 `dermamnist_split_info.csv`（10,015 行一一对应）、`HAM10000_metadata.csv`（`lesion_id` 与 `dx` 标签 100% 匹配）、18 对 `newly_discovered_duplicates.csv` 及 `pixel_sha256` 并查集，与 [split_manifest.csv](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/split_manifest.csv) 构成精确双射；组内标签冲突数 `0`；`train > val > test` 优先级重放 100% 一致。[cross_resolution_index_verification.csv](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/cross_resolution_index_verification.csv) 覆盖全部 10,015 行，100% 最近邻属同病灶组，最大自身 RMSE `11.29/255`。
3. **三集合互斥与拟合隔离**：锁定清单 SHA256 与 `protocol_lock.json` 一致；train（8,055 图 / 5,667 病灶）、val（733 / 636）、test（1,227 / 1,149）均含全部 7 类，`sample_id` 与 `lesion_group` 两两交集均为 `0`。核验 `PCA_LogReg_best.joblib` 中 `PCA.n_samples_ = 8055`、`StandardScaler.n_samples_seen_ = 8055`；核验深度模型 `train_images` 全量 `8055`、半量 `4012`，类别权重 `N/(7*n_c)` 仅由对应训练集计算（[src/formal_training.py:149](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_training.py#L149)）。
4. **50% 稳健性子集**：独立用 `np.random.default_rng(0)` 按病灶分层抽样重放，与 [train_50pct_manifest.csv](file:///home/wll/bme1323/dermamnist_benchmark/outputs/robustness/train_50pct_manifest.csv)（4,012 图 / 2,833 病灶，7 类齐全）逐行完全一致，组内图像全部保留，与 val/test 病灶交集为 0；`ResNet18_50pct` 与 `DeiT-Tiny_50pct` 的 `execution_lock.json` 中 `train_sha256` 与 `val_sha256` 完全一致。
5. **病灶独立 vs 患者独立**：中英文正式报告均明确写明“已知校正病灶组互斥，患者独立性及未知重复仍未建立”，未越界宣称患者独立。

### B. 正式训练执行与协议合规性（通过）

1. **PCA 基线（9 组候选）**：[pca_search.csv](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/pca_search.csv) 完整包含 `[32,64,128] × [0.1,1.0,10.0]` 全部 9 组且全部收敛；`d=64, C=1.0` 与 `d=64, C=10.0` 在验证病灶 Macro-F1 上平局（`0.38068920`），按协议平局规则正确选中更小 C（`d=64, C=1.0`）；[pca_portability_check.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/platform/ubuntu/pca_portability_check.json) 验证 Mac CPU 拟合管线在 Ubuntu CPU 上推理最大概率差 `1.76e-5`、argmax 100% 一致、未重拟合。
2. **11 次深度训练逐轮核验**：
   - **预训练权重**：[pretrained_revisions.json](file:///home/wll/bme1323/dermamnist_benchmark/configs/pretrained_revisions.json) 锁定的 3 个 Hugging Face 快照（`resnet18.tv_in1k`、`deit_tiny_patch16_224.fb_in1k`、`swin_tiny_patch4_window7_224.ms_in1k`）均存在于本地 `.cache/huggingface/hub/` 且 SHA256 与 `pretrained_weights.json` 100% 匹配。11 个正式 `best.pt` 哈希两两互不相同，全部经过 11–22 轮训练（`best_epoch` 分布在 6–21），`last_backbone_updated=True` 且 `selected_backbone_updated=True`，无“只训头部”或种子重复现象。（注：`checkpoints/pilot/` 在 Ubuntu 迁移包中为空目录，无法做二进制哈希对比，但 Pilot 仅训 5 轮且用 20% 数据，正式实验的 11–22 轮训练历史与全量/半量清单哈希已充分排除混用。）
   - **调度、早停、BN 与梯度累积**：逐轮重放全部 11 份 `training_history.csv`，确认前 2 轮为 `head`（`backbone_lr=0, head_lr=1e-3`，仅分类头可训练），第 3 轮起 `finetune`（全参数可训练，cosine 公式 `lr0*(1+cos(pi*(j-1)/20))/2` 最大误差 `8.21e-17`），`bad_epochs` 在微调入口重置且 `patience=5` 严格按 `score > best` 计数，9 次早停 + 2 次跑满 22 轮（`DeiT-Tiny_full_seed2`、`DeiT-Tiny_half_seed0`），重放的 `best_epoch` 与 `best_validation_macro_f1` 误差 `0.0`，且独立复算各 run 的 `validation_image.csv` 病灶 Macro-F1 误差 `0.0`。ResNet18 全部 4 次运行 `BN_statistics_fixed=True`（源码 [src/formal_training.py:30-32,259-260](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_training.py#L30-L32) 冻结 BN 运行统计并终检校验），DeiT-Tiny/Swin-T 无 BN 层故为 `False`。梯度累积在残余窗口按实际目标类别权重和归一化（[src/formal_training.py:62,72](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_training.py#L62)），单测已验证精确等价。
   - **CUDA 实机执行与成本口径**：[environment_latest.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/platform/ubuntu/environment_latest.json) 与 3 份 `outputs/platform/ubuntu/smoke/*_cuda_smoke.json` 证实全部深度计算运行于 `NVIDIA GeForce RTX 4060 Laptop GPU`（8 GiB, capability 8.9, CUDA build 12.6, driver `580.196.07`, `torch 2.9.1+cu126`, `pip check` 0 错误, `cuda_backward=True`, FP32, AMP=False, TF32=False, deterministic=True）；11 次运行 `cuda_peak_allocated_bytes` 为 408–972 MB。成本口径上，深度模型 `training_wall_s` 为同步后的活跃训练/验证/存盘墙钟（不含预训练加载 0.12–0.71s 与最终重载复核 1.28–4.05s）；PCA 的 `2.377s` 为 9 组网格搜索+共享 PCA+预处理总耗时（最佳单候选 `fit_and_validate_s=0.0269s`，重载与数值检查 `1.013s`，测试推理 `0.526s`）——该拆分在 `PCA_LogReg_stage_summary.json` 中记录清楚，但在最终报告与 `final_runtime.csv` 中未展开呈现（见问题 DEL-4）。

### C. 最终测试锁定、可追溯性与退出验证（通过，附本地证据边界）

1. **完整哈希链核验**：
   - [test_checkpoint_lock.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/test_checkpoint_lock.json) 中 `protocol_sha256`、`test_manifest_sha256`、`PCA_checkpoint_sha256`、全部 11 组深度的 `checkpoint_sha256` 与 `result_sha256`、以及 `analysis_code_sha256`（`formal_evaluation.py`、`formal_statistics.py`、`metrics.py`）均与当前磁盘文件 100% 匹配。
   - 全部 11 次深度运行的 `code_identity()` 与当前源码 100% 一致（训练过程无源码漂移）。
   - 全部 12 份 `outputs/main/test/*/complete.json` 的 `test_lock_sha256` 与所有产物 SHA256 100% 匹配，且无任何 `.tmp` 文件被纳入锁。
   - [final_report_artifacts.json](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/final_report_artifacts.json) 的 `test_lock_sha256`、`report_source_sha256`（`formal_reports.py`）及全部 13 个报告/CSV/PNG 文件 SHA256 100% 匹配。
2. **退出验证证据**：`stage_status.json` 中全部 7 阶段均为 `completed`、`process_state=exited`、`process_exit_verified=true`；Stage 1 另有 `stage1_checks.json`（PID `33326`），Ubuntu 5 个深度阶段与最终测试均有完整控制台日志 `outputs/platform/ubuntu/*_console.log` 记录 `verify-stage`/`verify-test` 输出的退出核验信息。
3. **时间戳与不可否认性边界**：文件修改时间顺序自洽（最晚训练 `result.json`：`2026-12-09T20:47:10+0800` → `test_checkpoint_lock.json`：`20:48:30` → 首个测试 `complete.json`：`20:48:30`）。但按严格审计标准，本地文件系统时间戳与日志只能作辅助证据，**现有证据不足以在密码学意义上排除“在最终锁定前曾运行并手动清理过旧测试”的理论可能**；仅能确认现有全部产物内部链条严密一致、无任何重训或测试后选优痕迹。

### D. 从已有预测独立复算结果（通过）

编写完全独立的复算逻辑 [verify_all.py](file:///home/wll/bme1323/dermamnist_benchmark/outputs/acceptance_gemini_final/verify_all.py)（不导入 `src/metrics.py` 或 `src/formal_statistics.py`），在 CPU 上对全部 12 组测试预测逐一核验：

1. **预测完整性**：全部 12 份 `test_image.csv`（1,227 行）与 `test_manifest.csv` 在 `sample_id`、`lesion_group`、`label` 上逐行对齐；概率均有限、落于 `[0, 1]`、行和误差 `≤ 1e-5`；`prediction` 与 `argmax` 100% 一致。
2. **独立复算结果与最大误差（容差 `1e-12`）**：

| 核对项 | 最大绝对误差 | 说明 |
| :--- | :---: | :--- |
| `test_image.csv` 组内均值聚合 vs `test_lesion.csv` | `9.00e-08` | PyTorch `float32` 概率均值 vs pandas 读入 `float64` 均值舍入差；所有 1,149 × 12 个病灶 `argmax` 100% 一致 |
| 24 组（12 运行 × 图像/病灶）4 项指标 vs `final_metrics.csv` | `1.11e-16` | float64 机器精度内完全一致 |
| 168 行逐类 P/R/F1/support vs `final_class_metrics.csv` | `1.11e-16` | 固定 7 类、`zero_division=0`，support 100% 精确一致 |
| 24 个混淆矩阵 vs `test_*_confusion.json` | `0`（完全相等） | 24/24 精确一致 |
| 种子均值与样本 SD（`ddof=1`）vs `final_metrics_summary.csv` | `1.61e-16` | 确证深度模型为逐 seed 计算后再汇总均值与 `ddof=1` SD |
| 主结果表 vs `main_result_table.csv` | `5.55e-17` | 完全一致 |
| 2,000 次配对分层 bootstrap 点估计 vs `paired_macro_f1_summary.csv` | `8.33e-17` | 完全一致 |
| 2,000 次配对分层 bootstrap 95% CI vs `paired_macro_f1_summary.csv` | `1.87e-16` | 完全一致 |
| 2,000 次原始抽样数组 vs `paired_macro_f1_draws.npz` | `2.98e-16` | 确证同一次类内分层病灶抽样复用于全部模型与种子 |

3. **核心统计数字复核结果**：
   - 主实验病灶 Macro-F1（3 种子均值 ± SD / 95% 病灶 bootstrap CI）：`PCA_LogReg` `0.35000` (`[0.31241, 0.38764]`)、`ResNet18` `0.76202 ± 0.02130` (`[0.71275, 0.80542]`)、`DeiT-Tiny` `0.78106 ± 0.02963` (`[0.73536, 0.82382]`)、`Swin-T` `0.81093 ± 0.01361` (`[0.77385, 0.84744]`)——与中文报告完全一致。
   - 主要效应（三对应 seed 的 `DeiT-Tiny − ResNet18` 差值均值）：**`0.01904`**，95% CI **`[-0.02030, 0.05895]`**（独立另换 bootstrap 种子 `2026` 复算 95% CI 为 `[-0.02102, 0.05940]`，同样跨零，结论稳健）。
   - 50%/100% 稳健性（仅 seed=0，同一次抽样配对）：`delta100 = -0.01214` (`[-0.06479, 0.03844]`)、`delta50 = 0.14664` (`[0.07856, 0.21023]`)、`delta50 - delta100 = 0.15879` (`[0.06832, 0.24586]`)——与中文报告完全一致。

### E. 历史 v2 修复核实与回归检查（通过）

对照 [acceptance_v2_fixes.md](file:///home/wll/bme1323/dermamnist_benchmark/outputs/code_checks/acceptance_v2_fixes.md) 逐项核验：
1. **报告/统计代码与训练身份解耦**：`code_identity()`（[src/formal_runtime.py:231-235](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_runtime.py#L231-L235)）已移除 `formal_reports.py` 与 `formal_statistics.py`；报告源码哈希记入 `final_report_artifacts.json`；测试与统计实现通过 `analysis_code_identity()` 在 `test_checkpoint_lock.json` 单独锁定。单测 `test_report_and_stats_changes_do_not_invalidate_training_identity` 通过。
2. **驱动变化告警不阻断**：`execution_identity()` 不再强锁驱动版本，`observe_environment()` 与 `frozen_checkpoints()` 记录驱动变化并发 `RuntimeWarning`，其余 CUDA build/设备/依赖/协议仍强校验。相关 2 项单测通过。
3. **训练前 microbatch 冲突检查**：`preflight_existing_runs()` 在 `run_main.py:176` 与 `train_model():339` 均在 CUDA/smoke/训练之前检查全部种子（含跳过种子）。独立隔离脚本 `verify_section_e.py` 验证 API 与 CLI 均零计算即拦截。
4. **平台目录、test 异常恢复、`.tmp`、PID 与归档限制**：`platform_output()` 按系统分流 `ubuntu`/`darwin`；`evaluate_test()` 捕获 `BaseException` 更新 `interrupted`/`failed`；`run_test.sh` + `verify-test --mark-exited` 核验真实退出；`artifacts` 收集跳过 `.tmp`；`verify_stage`/`verify_test` 拦截无效 PID 与 `PermissionError`；`archive_stage` 拒绝后续任意非 `awaiting_user_start` 阶段且在 test 锁后禁止归档。20 项安全单测 + 4 项隔离回归全部通过。
5. **表格格式**：`table()` 对整数浮点按整数输出，正式报告显存字节无 `.00000` 尾缀。

### F. 报告、图表与课程交付核查（工程汇总通过；图表有 1 处遮挡；课程论文/PPT 缺失）

- **数字与表述一致性**：中英文报告、主表、bootstrap 汇总数字完全一致；主比较区间跨零表述准确；未将 Swin-T 宣称为 SOTA；少数类（如测试集 `df` 仅 8 个病灶、`vasc` 16 个病灶）、单 seed 稳健性、患者独立性未知、预训练/模型规模差异及跨硬件（Mac CPU vs Ubuntu CUDA）成本不可直接排名均有明确说明。
- **8 张图表逐张目视检查**：
  - `01_class_distribution.png`、`02_training_curves.png`、`05_confusion_seed0.png`、`08_label_budget.png` 清晰准确。
  - **`07_performance_cost.png` 发现实质视觉缺陷**：`ResNet18 (CUDA)` 文字标注直接穿过并遮挡 `DeiT-Tiny (CUDA)` 绿色散点，且 x 轴因 `margins(.25)` 延伸至负时间（约 -7 min）。
  - `03_test_performance.png`、`04_paired_effects.png`、`06_per_class.png` 存在若干可读性小改进空间（见可选改进）。
- **课程要求核对**：工作区不含 `bme1323_fall2026_lecture14.pdf` 原文，仅含项目提取文本摘录 [course_requirements_119-125.txt](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/course_requirements_119-125.txt) 与 [course_requirements_131.txt](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/course_requirements_131.txt)。所有“Minimum Project Requirements”的实验与技术要件均已满足，但 **4 页 Proposal、8 分钟展示 PPT（50%）与完整会议论文格式 Final Project Report（40%）尚未产出**。

---

## 四、问题清单（按四类分开）

### 1. 影响科学有效性或结果正确性的问题
**无。** 经独立重放数据映射/去重/子集抽样、逐轮复核 11 次训练历史、全链路哈希校验与完全独立的指标/2,000 次配对 bootstrap 复算，未发现任何数据泄漏、训练协议违规或统计计算错误。

### 2. 影响运行、恢复或复现的问题

1. **[低] 正式测试完成后全量 `pytest` 存在过时前置假设并触碰真实锁文件**
   - **位置**：[tests/test_formal.py:153-160](file:///home/wll/bme1323/dermamnist_benchmark/tests/test_formal.py#L153-L160)，[tests/test_formal.py:272](file:///home/wll/bme1323/dermamnist_benchmark/tests/test_formal.py#L272)
   - **触发条件**：正式测试完成、生成 `outputs/main/test_checkpoint_lock.json` 后直接执行 `pytest tests/test_formal.py`。
   - **验证证据**：第 155 行直接断言真实 `runtime.MAIN/'test_checkpoint_lock.json'` 不存在；第 272 行调用 `run_main.main(...)` 会以追加模式打开真实 `outputs/main/.execution.lock`。本次验收将这两项排除后运行其余 20 项单测全部通过，并在 `verify_section_e.py` 中用 `/tmp` 隔离复测了同等逻辑（均通过）。
   - **影响范围**：仅影响测试完成后的回归测试体验，不影响任何正式实验产物。
   - **最小修复建议**：在这两个测试中用 `monkeypatch` 将 `MAIN` 与 `run_main.exclusive` 重定向至 `tmp_path`。

2. **[低] `stage_status.json` 中 `test_statistics` 缺少 `started_at` / `completed_at` 时间戳**
   - **位置**：[src/formal_evaluation.py:97, 143](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_evaluation.py#L97)，[outputs/main/stage_status.json:55-60](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/stage_status.json#L55-L60)
   - **触发条件**：正常执行 `run_main.py test --authorize-test`。
   - **验证证据**：读取 `stage_status.json` 可见前 6 个阶段均有 `started_at` 与 `completed_at`，仅 `test_statistics` 缺失。
   - **影响范围**：仅轻微影响状态文件字段一致性；起止时间仍可由 `environment_*.json` 与文件时间戳辅证。
   - **最小修复建议**：在 `formal_evaluation.py` 第 97 行和第 143 行的 `state_update` 中补传 `started_at=now()` 与 `completed_at=now()`（仅用于未来运行，无需重跑本次测试）。

### 3. 影响报告、图表或交付完整性的问题

1. **[高 / 针对课程最终提交] 缺少最终会议论文、8 分钟展示材料及正式 Proposal 文档**
   - **位置**：工作区整体（当前仅有 [main_report_zh.md](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/main_report_zh.md) 56 行摘要与 [experiment_summary_en.md](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/experiment_summary_en.md) 约 260 词摘要）
   - **触发条件**：直接提交当前仓库作为课程最终交付。
   - **验证证据**：全目录检索无 `.pptx`、`.tex`、`.docx` 或完整论文/展示文件；对照课程摘录 [course_requirements_119-125.txt](file:///home/wll/bme1323/dermamnist_benchmark/outputs/audit/course_requirements_119-125.txt)，缺少占 50% 的 8 分钟展示与占 40% 的完整会议论文（Introduction、Background and Related Work、Methods、Experiments、Results、Discussion、Conclusions、References）。
   - **影响范围**：直接阻断课程最终交付（不阻断实验工程验收）。
   - **最小修复建议**：基于已验收通过的 CSV/JSON/图表，撰写完整会议论文与 8 分钟展示 PPT。

2. **[中] 图 7（`07_performance_cost.png`）存在标签文字遮挡数据点与负时间坐标轴**
   - **位置**：[outputs/main/figures/final/07_performance_cost.png](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/figures/final/07_performance_cost.png)，[src/formal_reports.py:224-230](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_reports.py#L224-L230)
   - **触发条件**：使用固定偏移 `xytext=(4,5)` 与 `ax.margins(.25)` 绘制性能-成本散点图。
   - **验证证据**：直接目视检查生成图像，可见 `ResNet18 (CUDA)` 文字直接压在 `DeiT-Tiny (CUDA)` 绿色散点上方，且 x 轴左侧出现约 `-7` 分钟负值区域。
   - **影响范围**：若直接插入论文或展示幻灯片，会降低图表清晰度与专业性。
   - **最小修复建议**：调整 `ResNet18` 与 `DeiT-Tiny` 文本偏移（如 `ResNet18` 置左下方）并设 `ax.set_xlim(left=0)`（或 `-1`）后仅重新生成图表（`run_main.py report --final`）。

3. **[中] `README.md` 与 `UBUNTU_RUNBOOK_zh.md` 顶部状态说明过时，与已完成现状矛盾**
   - **位置**：[README.md:5](file:///home/wll/bme1323/dermamnist_benchmark/README.md#L5)，[UBUNTU_RUNBOOK_zh.md:3](file:///home/wll/bme1323/dermamnist_benchmark/UBUNTU_RUNBOOK_zh.md#L3)
   - **触发条件**：读者或课程教师首先阅读顶层文档。
   - **验证证据**：两处均写“CUDA 训练/深度主实验/50% 稳健性及 test 尚未执行”，与 `stage_status.json` 及全部实际产出矛盾。
   - **影响范围**：易造成交付状态误解。
   - **最小修复建议**：更新两处顶部段落，准确写明全部 7 阶段已完成并链接至最终结果文件。

4. **[低] 最终报告与 `final_runtime.csv` 未拆分 PCA 的搜索总成本/单候选拟合/重载/推理成本，且未汇总模型参数量与测试推理耗时**
   - **位置**：[outputs/main/main_report_zh.md:12, 41, 54](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/main_report_zh.md#L12)，[outputs/main/final_runtime.csv:2](file:///home/wll/bme1323/dermamnist_benchmark/outputs/main/final_runtime.csv#L2)
   - **触发条件**：在最终报告中对比四方法成本。
   - **验证证据**：`PCA_LogReg` 的 `2.37749s` 为 9 组搜索+预处理+共享 PCA 总耗时，但 `final_runtime.csv` 中 PCA 行的 `timing_scope` 与其余元数据列为空；测试推理耗时（PCA `0.526s`、ResNet18 `2.27–3.04s`、DeiT-Tiny `2.90–3.27s`、Swin-T `6.67–6.93s`）仅存于 `test/*/complete.json`。
   - **影响范围**：论文撰写效率与成本表述透明度略有不足。
   - **最小修复建议**：在最终论文/报告的成本表中补充参数量、测试推理耗时及 PCA 计时范围脚注。

### 4. 可选改进
- **图表细节优化**（[src/formal_reports.py:186-222](file:///home/wll/bme1323/dermamnist_benchmark/src/formal_reports.py#L186-L222)）：图 3 补充 `n=1,149 lesions` 与 `95% CI` 标注；图 4 去除 y 轴下划线并视觉区分主比较与次要比较；图 5 增加总标题注明病灶数与行归一化配色；图 6 将离散无序类别的折线改为分组柱状图/点图，并标注每类测试病灶支持数（特别是 `df n=8`, `vasc n=16`）与 PCA 单种子说明。

---

## 五、必须修复的最短清单（按交付目标）

> **全部项目均无需重新训练、无需重新推理、无需重算统计。**

| 序号 | 必须处理项 | 对应问题 | 所需动作类型 |
| :---: | :--- | :---: | :--- |
| 1 | 撰写完整会议论文格式 **Final Project Report**（含 Related Work、完整 Methods/Discussion/References）与 **8 分钟展示 PPT/讲稿**（以及如尚未提交的 ≤4 页 Proposal） | DEL-1 | **仅撰写文稿与展示材料** |
| 2 | 修复图 7（`07_performance_cost.png`）标签遮挡与负 x 轴，必要时同步在成本表补充 PCA 计时口径、参数量与测试推理耗时 | DEL-2, DEL-4 | **仅修改绘图/文稿**（可用 `run_main.py report --final` 重绘，不触发训练/推理） |
| 3 | 更新 `README.md` 与 `UBUNTU_RUNBOOK_zh.md` 顶部过时状态描述 | DEL-3 | **仅修改文稿** |
| 4 | （建议一并收尾）隔离 `tests/test_formal.py:153-160, 272` 对真实 `outputs/main` 的依赖，使交付后全量 `pytest` 可直接 22/22 通过 | RUN-1 | **仅修改测试代码** |

---

## 六、已执行与未能执行的验证范围

### 已执行验证
1. `.conda-ubuntu/bin/python outputs/acceptance_gemini_final/verify_all.py` → 退出码 `0`：全量核验官方 224 NPZ（MD5/SHA256 + 50 图原生分辨率对比）、10,015 行映射/并查集/优先级重放、50% 子集重放、PCA 9 候选与平局规则、11 次深度训练逐轮历史/LR/早停/BN/显存/哈希链、12 组测试预测与 2,000 次配对分层 bootstrap 独立复算（含备用种子 `2026` 复核）。
2. `.conda-ubuntu/bin/python outputs/acceptance_gemini_final/verify_section_e.py` → 退出码 `0`：`/tmp` 隔离验证跳过种子 microbatch 冲突拦截、未授权/未完成阶段测试拦截、test 锁后禁止训练与归档、平台诊断目录分流。
3. `.conda-ubuntu/bin/python -m pytest tests/test_formal.py -v -o cache_dir=/tmp/pytest_cache_derma -k "not test_no_test_without_explicit_authorization_and_completed_stages and not test_skipped_seed_microbatch_conflict_is_rejected_before_any_compute"` → 退出码 `0`（`20 passed, 2 deselected in 8.56s`）。
4. `bash -n scripts/setup_ubuntu.sh && bash -n scripts/run_stage.sh && bash -n scripts/run_test.sh` → 退出码 `0`。
5. 人工目视检查全部 8 张最终 PNG 图表与核心中英文报告、CSV、控制台日志。

### 未能执行 / 超出边界的验证
1. **未重训、未重拟合 PCA、未重新执行真实 test 推理、未运行覆盖正式产物的报告生成命令**（受操作边界限制）。
2. **未能核对原始课程要求 PDF（`bme1323_fall2026_lecture14.pdf`）**：工作区内不存在该 PDF 文件，仅核对了项目内提取的文本摘录。
3. **未能对 Mac 端 Pilot checkpoints 做二进制哈希比对**：`checkpoints/pilot/` 在本机为空目录（已按迁移规则排除）。
4. **无法从本地文件系统提供密码学意义的“从未删除旧测试”证明**：本地哈希链与时间戳完全自洽，但无外部不可篡改审计服务。
