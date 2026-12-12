# DermaMNIST 分类项目重做方案

题目：**Benchmarking Transformer-Based Models for Dermatological Disease Classification**  
制定日期：2026-12-08  
目标：在现有 MacBook Air 上完成可复现的四方法分类比较，并满足 BME1323 课程项目要求。

## 1. 建议采用的研究范围

比较 **PCA + 多项逻辑回归、ResNet18、DeiT-Tiny、Swin-T**。其中 DeiT-Tiny 是采用 ViT 架构的轻量实现；Swin-T 是分层窗口注意力 Transformer 强对照。

主要研究问题：在相同 DermaMNIST 数据划分和有限本地训练预算下，轻量 Transformer 相对 CNN 是否改善七分类的类别均衡表现，其代价是多少？

预先指定主要比较为 **DeiT-Tiny 对 ResNet18**，主要指标为 **Macro-F1**。Swin-T 对 ResNet18、Swin-T 对 DeiT-Tiny，以及各模型对 PCA 基线的比较为次要分析。不得在看过测试集之后改为报告最有利的主要比较。

“SOTA”不是一个具体算法名称。这里将第四方法落实为 Swin-T，并在论文中准确称为 representative advanced Transformer / strong reference model。它并非已经核实的 2026 年 DermaMNIST 最优模型，论文不能宣称复现或超过当前 SOTA。Related Work 可以列出近期公开结果，但必须标明数据版本、分辨率、划分和预训练差异；不同协议的文献数字不放入同一受控实验排名。若老师要求严格意义上的最新 SOTA，该项模型需在 Pilot 阶段按对应论文重新确定，不能通过改称谓解决。

本项目研究迁移学习条件下的实际方法表现。所有深度模型使用 ImageNet-1k 预训练并接受本地微调；模型规模和预训练配方仍有差异，结论不解释为注意力机制的单独因果作用。

## 2. 电脑检查结果与可行性边界

本次实际读取到：

| 项目 | 结果 |
| --- | --- |
| 电脑 | MacBook Air |
| 芯片 | Apple M4，10 核 CPU、10 核 GPU |
| 统一内存 | 16 GB |
| 可用磁盘 | 约 274 GiB |
| 项目现有 Python 环境 | Python 3.9.6，PyTorch 2.2.2，torchvision 0.17.2 |
| 数据与统计工具 | medmnist 3.0.2，scikit-learn 1.6.1；timm 尚未安装 |
| 当前进程的 MPS 检查 | is_built=True，is_available=False |

硬件规模适合尝试以下小批量微调方案，但**现有执行环境尚未证明能使用 GPU，也没有实测完整模型的训练时间或峰值内存**。不能把硬件支持 MPS 等同于训练已验证。

第一步创建独立的原生 arm64 Python 环境，推荐 Python 3.11/3.12 与相互兼容的稳定 PyTorch、torchvision、timm。保存安装版本，并检查系统、Python 架构和 MPS 可用性；当前 False 的原因尚未确定，不能断言只是 PyTorch 版本导致。

验收顺序：MPS 张量运算与反向传播；三个深度模型各 100 个真实训练 batch；训练集完整 1 epoch 与验证。必须记录设备、耗时、系统内存压力、swap 和错误。只有通过后才按 MPS 时间安排正式运行；若仍不可用，先修复运行环境，不启动全部多种子 CPU 训练。

## 3. 对应 PPT 的必做要求

依据目录内 bme1323_fall2026_lecture14.pdf 第 118–131 页，重点为第 119–125 页和第 131 页。

| 课程要求 | 本项目的落实方式 |
| --- | --- |
| 一个主要问题、结局和指标 | Transformer 对 CNN；七类病灶诊断标签；Macro-F1 |
| 明确分析单位 | 主要分析为病灶；同一病灶的多张图像视为相关记录 |
| 统计基线 + 学习模型 | PCA + 多项逻辑回归；三个微调深度模型 |
| 独立评价、相关记录同组 | 基于 lesion_id 分组划分；训练/验证完成全部选择；最终测试锁定 |
| 效应量和不确定性 | ΔMacro-F1 与配对 bootstrap 95% CI |
| 至少一项稳健性分析 | 50% 对 100% 病灶标签预算，固定测试集 |
| 可复现 Python/R 代码 | Python、固定配置、数据审计、预测文件、环境和权重哈希 |
| Proposal 不超过 4 页 | Introduction / Pilot Project / Extended Project / Timeline |
| 最终论文 | Introduction / Background and Related Work / Methods / Experiments / Results / Discussion / Conclusions / References |

PPT 明列的交付时间：Proposal 2026-12-14 23:59，占 10%；8 分钟最终展示 2026-12-30 14:59，占 50%；最终论文 2027-01-09 23:59，占 40%。第 122 页还提到 12 月 14 日首次状态口头汇报，按课程后续通知核对；PPT 未注明时区，提交以课程系统时间为准。

## 4. 数据集与独立性处理

DermaMNIST 来自 HAM10000，10,015 张 RGB 皮肤镜图像，7 分类。官方原始 split 是 train 7,007 / validation 1,003 / test 2,005；官方同时提供 28、64、128、224 尺寸。上述数量仅描述原始数据，不能预填为清理后的正式数量。[1,2]

主要实验下载并锁定官方 **224 尺寸文件**，确认文件哈希、数组尺寸、标签顺序和版本。该文件与将默认 28 像素数组放大到 224 的操作应明确区分；必须记录实际数据来源，不能仅写 input size=224。

七类标签为 actinic keratoses and intraepithelial carcinoma、basal cell carcinoma、benign keratosis-like lesions、dermatofibroma、melanoma、melanocytic nevi、vascular lesions。输出训练/验证/测试的类别计数与病灶计数，不预设类别均衡。[1]

### 必须处理的病灶泄漏

2025 年的一项数据审计指出，官方 DermaMNIST 中同一病灶的不同图像可能跨 split；像素完全不同也可能属于同一病灶，因此只做 SHA256 去重不能解决这一问题。[3]

执行步骤：

1. 从公开审计仓库的 metadata、原始划分信息及 HAM10000 元数据恢复 `official_split + original_index -> image_id -> corrected_lesion_group`。公开仓库已经提供纠正后的 metadata，但它与当前 NPZ 数组行号的逐行对应关系仍须实际验证，不能按 CSV 行顺序猜测。[4]
2. 核验映射一一对应、标签一致、样本覆盖完整。完全重复图像及已确认的跨 ID 同病灶应并入相同 group；标签冲突应在训练前记录并处理。
3. 为尽量保留原始划分结构，预先固定优先级 Training > Validation > Test：group 若出现在 Training，将该 group 的其他图像移到 Training；其余 group 若出现在 Validation，将其他图像移到 Validation；剩余进入 Test。所有方法共享这一份清理后划分。
4. 同时满足 train/val/test 的 group 交集为空，并列出每一步移动数量和最终类别数量。这是“官方图像的病灶清理划分”，不能将其冒充为未经修改的官方 split，也不等同于更换图像生成方式后的 DermaMNIST-C。
5. 核验每类在 train、validation、test 均有足够病灶；若某类无样本或无法训练/评价，必须在开发阶段重新制定固定的病灶分层划分，记录原因，随后锁定，不能利用测试表现反复选划分。
6. 无法验证映射时，可在官方 split 上完成开发性 Pilot，但独立测试的主分析保持未完成状态。不得把官方划分称为病灶独立，也不得将无法分组当作已经满足第 131 页要求。

主分析先对同一病灶的图像 softmax 概率取平均，再取 argmax；由此得到每病灶一个预测。病灶标签须一致。主要结论适用于病灶，不自动推及患者；没有患者标识时无法宣称患者独立。

同时报告图像级指标作为辅助结果，但清理后 split 与官方公开榜单不能直接比较。若时间充足，可附原始 split 的探索性结果并单独标注已知泄漏风险，不作为主结论。

## 5. 四种方法的具体实现

| 方法 | 实现 | 本地训练内容 | 起始 batch |
| --- | --- | --- | --- |
| PCA 基线 | RGB 下采样至 64×64 → 像素向量 → PCA → 特征标准化 → 多项逻辑回归 | PCA 和逻辑回归在 CPU 拟合 | 不适用 |
| ResNet | ResNet18，ImageNet-1k 权重，分类头改为 7 类 | 先训练分类头，再微调全部层 | 16 |
| ViT 路线 | `deit_tiny_patch16_224.fb_in1k`，约 5.7M 原始参数 | 非蒸馏版；先头部、再全部层 | 8 |
| 强 Transformer 对照 | `swin_tiny_patch4_window7_224.ms_in1k`，约 28.3M 原始参数 | 先头部、再全部层 | 4 |

DeiT 和 Swin 的参数量来自原始 1,000 类模型卡；替换 7 类头后应由代码重新计算并报告。[5,6] ResNet18 可使用兼容的 timm ImageNet-1k 版本以统一接口，固定精确 checkpoint ID。

PCA 使用 `randomized` 求解，固定随机种子，候选维度 `[32,64,128]`，逻辑回归 `C=[0.1,1,10]`。在训练集上拟合最大维 PCA，复用其前几个分量；PCA 之后的 StandardScaler 也只拟合训练特征；使用 validation Macro-F1 选参数，平局依次选更低维、更小 C。PCA 不单独完成分类，因此报告中必须写完整方法名。

三种深度方法均输入 224×224，采用一致的 ImageNet mean/std、相同训练增强和相同评估变换。训练增强限定为水平/垂直翻转与小角度旋转，不使用激进裁剪或强颜色改变；验证和测试不使用随机增强。统一 resize 规则并记录相对各 checkpoint 推荐预处理的偏离。

PCA 的 64 像素压缩是统计基线管线的一部分，因此比较的是完整方法。不能把 PCA 对深度网络的差异全部归因于学习算法本身。必要时补充一个 128 像素 PCA 基线作为低成本敏感性分析，但不列入必做训练量。

类别不平衡：只用训练集计算 `w_c=N/(7*n_c)`，逻辑回归使用相应 class_weight，深度方法使用相同类别权重的交叉熵。主实验不再叠加加权采样。少数类病灶数、F1 和 Recall 必须逐类报告。

## 6. 本地训练预算

### 主配置

- 设备：MPS 可用并通过 smoke test 后使用 MPS；PCA、指标和 bootstrap 在 CPU。
- 精度：先采用 float32；主方案不依赖混合精度或 CUDA 专用算子。
- 一次只运行一个模型；数据在 CPU 以 uint8 保存，按 batch 转换，不把完整图像张量常驻 GPU。
- DataLoader 起始 `num_workers=0`，稳定后对比 2；不默认开启 CUDA 专用优化或 `torch.compile`。
- 有效 batch 目标 32：ResNet18 用 16×2 累积，DeiT-Tiny 用 8×4，Swin-T 用 4×8。累积不能使 ResNet BatchNorm 等价于 batch=32，须记录实际 microbatch；微调阶段固定 ResNet 的预训练 BN 运行统计，仿射参数可训练。
- 优化器 AdamW；先仅训练头部 2 epochs，lr=1e-3；随后解冻，backbone lr 起始 3e-5、头部为其 10 倍，weight decay=1e-4，cosine 调度。
- 解冻阶段最多 20 epochs；validation Macro-F1 早停，patience=5。按验证集指标保存最佳 checkpoint，平局取更早 epoch。
- 正式重复种子 `[0,1,2]`，共享数据划分，分别记录初始化、shuffle 和数据增强随机种子。

### 有限调参

Pilot 使用 seed=0，在训练部分数据与 validation 上调通；短试训练只能给出可行性证据。若预算允许，对三个模型各比较 backbone lr `[1e-5,3e-5,1e-4]`，每个候选相同的 2+5 epoch 预算；各自选 validation Macro-F1 最好的配置，之后从原始预训练权重重新初始化，运行正式 2+20 epoch 训练。短试训练的未收敛指标不能充当最终模型结果。

选配置后，三个正式种子都使用固定配置。不得按测试集挑种子、挑 checkpoint 或延长训练。

### 训练量与耗时计算

主实验为三个深度模型各 3 次，合计 **9 次训练**；PCA 基线一个固定训练结果即可，不需要为了凑三种子重复相同确定性拟合。

先测每个模型完整 epoch 和验证耗时，再按以下方式估算：

`主实验时间 ≈ Σ模型 Σ种子 (头部阶段耗时 + 实际微调 epochs × 每 epoch 耗时 + 验证/存盘耗时)`。

MacBook Air 的长时间持续运行可能受散热影响，因此计时应包含连续运行几轮后的速度。当前没有足够证据承诺“每模型几分钟”或“全部几小时”。

### 内存或时间不足时的固定处理顺序

1. 降低 microbatch，并提高梯度累积；不改变测试集、主要指标或模型定义。
2. 减少同时占用内存的程序，继续单进程顺序训练；检查是否将图像提前转成了整库 float32。
3. 若仍无法完成，在查看测试标签结果前统一切换为部分微调：ResNet18 的 layer4、DeiT 最后 2 blocks、Swin 最后 1 stage，加各自分类头，其余层冻结并保持 eval。三个方法按同一层级重新运行并清楚标注，不能只让某一个方法偷偷更换训练方式。
4. 资源不足时先保证四方法单种子、主比较 CI 和一个稳健性检查，三种子作为第二优先级；单种子结果不能声称已经衡量训练随机性。

## 7. 评价与统计分析

### 主要和辅助指标

主要指标：七类 Macro-F1，固定标签集合，即使某模型从不预测某类也将该类纳入；`zero_division=0`。主要效应量：

`ΔMacro-F1 = Macro-F1(DeiT-Tiny) - Macro-F1(ResNet18)`。

辅助指标：Balanced Accuracy（即七类 Macro Recall，不重复当作两个独立指标）、Accuracy、macro one-vs-rest ROC-AUC、每类 Precision/Recall/F1/support、混淆矩阵。AUC 使用完整七维概率而非硬标签。

效率指标：总参数、可训练参数、训练墙钟时间、完整 epoch 时间、推理时间、系统内存和 MPS 分配内存。MPS 是异步设备，测推理时间前后需 synchronize，并先 warm-up；报告 batch、输入尺寸、计时是否包含预处理，所有模型采用相同计时定义。[7]

### 配对 bootstrap

在同一测试病灶集上，对两个方法使用同一组抽样病灶，保持配对，重复 2,000 次。按真实类别分层抽样病灶，每次重算两方法 Macro-F1 及其差值，取 2.5% 和 97.5% 分位数作 95% CI。不得分别独立抽样两个方法后相减。

三种子主效应定义为三组对应 seed 差值的平均值。每次 bootstrap 对所有种子复用相同病灶抽样，并对三个差值取平均。该 CI 主要量化给定已训练模型下测试病灶抽样的不确定性；训练随机性另外报告各 seed 结果和 mean±SD。三种子不能当作病灶样本量，也不宜用 n=3 的 t 检验替代病例配对分析。

如另外对图像级 Macro-F1 计算 CI，应抽样病灶簇并保留簇内所有图像，不能把同病灶图像当作独立样本。

CI 覆盖 0 时表述为证据不足以确认优势；不等于证明两个模型完全相同。次要多模型比较以效应量和 CI 描述，若加正式多重显著性检验，需预先规定检验族并校正。

## 8. 最小稳健性检查

预先指定 **50% 对 100% 训练标签预算**：在训练集内按病灶分层抽取 50% groups，保留全部 7 类，不拆分病灶；验证和测试完全不变。

为控制本机工作量，必做仅重训主比较 ResNet18 与 DeiT-Tiny，seed=0，各一次；100% 的 seed=0 直接复用主实验。因此额外仅 **2 次深度训练**。两方法使用完全相同的训练子集，并在子集上重算类别权重。比较 ΔMacro-F1 的方向、幅度和 CI，检查小样本下模型排名是否稳定。

完整最小矩阵：9 次主深度训练 + 2 次稳健性深度训练 + PCA 基线 + 少量统一预算调参。扩大到四模型完整学习曲线不是必做。

## 9. 按课程流程推进

### Introduction

解释皮肤镜七分类、少数类和本地资源限制；提出明确主要问题。贡献定位为受控、可复现、含统计不确定性的 benchmarking，不要求发明新网络。

### Pilot Project：12 月 14 日前

1. 完成独立环境、MPS 检查、数据和 group 映射审计。
2. 仅从正式训练集抽取约 20% 病灶作开发训练，validation 用于可行性检查；正式测试保持锁定。划分清理应先于抽样。
3. 跑通 PCA 分类以及三个深度模型各 2+3 至 2+5 epochs；小样本训练过程中若病灶 mapping 未完成，只报告开发性结果。
4. 给出真实的验证指标、训练曲线、每 epoch 时间、内存与已知问题；短试结果不用于宣布最终优胜者。
5. Proposal 不超过 4 页，按四个指定部分组织；可分配 Introduction 约 0.75 页、Pilot 约 1 页、Extended 约 1.5 页、Timeline 约 0.5 页。

### Extended Project

锁定正式数据清单与训练方案，运行四方法和三种子主实验、配对统计、类别级分析和标签预算稳健性检查。正式测试只在配置锁定后统一评价；不要边看测试错误边继续改模型。

### Timeline

| 日期 | 里程碑 | 可检查产物 |
| --- | --- | --- |
| 12 月 8–9 日 | 环境与数据审计 | MPS 检查、映射覆盖、类别与病灶数、审计结论 |
| 12 月 10–12 日 | 四方法 Pilot 与预算测量 | 验证指标、曲线、速度、内存、实际设备 |
| 12 月 13–14 日 | 完成并提交 Proposal | ≤4 页，四个规定部分，真实 Pilot 结果 |
| 12 月 15–18 日 | 固定配置与正式单种子 | 锁定协议、四方法可重跑结果 |
| 12 月 19–22 日 | 三种子与稳健性训练 | 主实验预测、额外 50% 训练结果 |
| 12 月 23–26 日 | 统计与图表 | 主效应 CI、类别分析、效率、稳健性图 |
| 12 月 27–29 日 | 准备 8 分钟展示 | 主线清楚的幻灯片与讲稿 |
| 12 月 30 日 | 最终展示 | PPT 标示提交时间 14:59 |
| 12 月 31 日–1 月 8 日 | 完善会议论文与复现说明 | 全文、引用、代码、补充材料 |
| 2027 年 1 月 9 日 | 提交最终报告 | PPT 标示提交时间 23:59 |

## 10. 预期文件与图表

在当前项目内新建 `dermamnist_benchmark/` 进行重做，旧 BloodMNIST 检索项目作为历史结果保留。旧图像特征缓存与检索指标不能用于本项目的新结果；可复用通用日志、绘图、环境经验以及兼容的原始 ImageNet 权重。

建议最终结构：

```text
dermamnist_benchmark/
  PROJECT_PLAN_zh.md
  README.md
  requirements-lock.txt
  configs/
  src/
  data/metadata/
  outputs/audit/
  outputs/pilot/
  outputs/main/
  outputs/robustness/
  checkpoints/
  reports/
```

必须保存：`data_audit.csv`、`split_manifest.csv`、`protocol_lock.json`、环境版本、checkpoint SHA256、每轮日志、每图像预测概率与 lesion_id、每病灶聚合概率、每 seed 指标、bootstrap 分布和 summary。

主结果表每行一个方法，列出 Macro-F1、95% CI、Accuracy、macro AUC、参数量和耗时；另表给出预指定 ΔMacro-F1 和配对 CI。PCA 的训练成本与推理成本按完整管线计算。

建议图表：类别/病灶分布，四方法 Macro-F1 与 CI，主要差值 CI，归一化混淆矩阵，逐类 Recall/F1，训练曲线，性能对耗时散点图，50%/100% 标签预算比较。展示时取最有信息的 4–5 张；单张注意力图不能被解释为临床因果证据。

当前交付为研究与执行方案，尚未下载新数据、安装新环境或运行新项目训练，也未生成新的分类性能结果。

## 参考依据

- 课程要求：本地 `bme1323_fall2026_lecture14.pdf`，第 118–131 页。
- [1] MedMNIST 官方元数据：https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py
- [2] MedMNIST 官方网站：https://medmnist.com/
- [3] Abhishek, Jain, Hamarneh (2025). Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets. Scientific Data 12, 196. https://pmc.ncbi.nlm.nih.gov/articles/PMC11787307/
- [4] 上述论文代码与 metadata：https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets
- [5] DeiT-Tiny 官方模型卡：https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k
- [6] Swin-T 官方模型卡：https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k
- [7] PyTorch MPS 文档：https://docs.pytorch.org/docs/stable/notes/mps.html

外部资料核对日期：2026-12-08。模型实际兼容性、数据映射和运行预算仍须由 Pilot 验证。
