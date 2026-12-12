# DermaMNIST Pilot 预实验报告

## 实际完成状态

已完成方法：PCA + multinomial logistic regression, ResNet18, DeiT-Tiny, Swin-T。未完成方法：无。
所有数字均来自本地保存的验证预测；本阶段未运行 test 推理、测试指标、三种子正式训练或 50% 预算正式训练。
已阅读课程 PDF 第 119–125、131 页；Pilot 用于可行性证据，正式阶段仍需独立评价、主要效应不确定性和稳健性分析。

## 环境与本机可行性

项目独立 Conda 环境 `.conda`，原生 arm64 Python 3.12.16。
依赖版本见 requirements-lock.txt 和 outputs/audit/conda-explicit.txt。
新环境在沙箱内 MPS=False；沙箱外 MPS=True，张量反向传播检查为 {'passed': True, 'device': 'mps:0'}。
这是同一新环境的进程访问差异，不能把旧环境失败归因于硬件不支持，也未证明升级本身导致成功。
实际设备逐模型见成本表。深度模型使用 float32、单模型顺序运行；CPU 保存 uint8 数组，DataLoader workers=0。

## 数据、独立性与固定清单

病灶映射可靠性判定：True。lesion-independent within available corrected groups; patient independence unknown。按可用 lesion_id、人工确认重复对与像素重复的并查集合并为 corrected group；已知相关记录保持同组。仍不能保证未发现的同病灶图像或患者独立。
官方 224 数据 MD5：`8974907d8e169bef5f5b96bc506ae45d`；SHA256：`0143c9ae425867916d9d2a7769ed1a9b7b8c5eb9324a4bb384be6ef4d42da22d`。
数据来自 MedMNIST 官方 224 文件，并非由默认 28 数组放大。medmnist=3.0.2。
原始与清理后数量、逐类数量、映射内容核验、标签冲突和移动记录见 outputs/audit/。
抽样 seed=0，按类别约 20% 病灶组，保留全部图像；所有方法使用同一份训练/验证清单。
Pilot 训练 1605 张图像、1133 个病灶组；验证 733 张图像、636 个病灶组。
清单及配置 SHA256 保存于 sampling_config.json；不依据验证表现重新抽样。

## 四方法验证结果

| method | unit | status | Macro-F1 | Accuracy | Balanced Accuracy | macro OVR AUC |
|---|---|---|---|---|---|---|
| PCA + multinomial logistic regression | lesion | completed | 0.2964 | 0.5566 | 0.3992 | 0.8077 |
| ResNet18 | lesion | completed | 0.4678 | 0.7642 | 0.5609 | 0.9282 |
| DeiT-Tiny | lesion | completed | 0.5351 | 0.7893 | 0.6256 | 0.9358 |
| Swin-T | lesion | completed | 0.4806 | 0.7767 | 0.6040 | 0.9557 |

主要分析单位为 lesion。同组七维概率平均后得到病灶预测，另附图像级指标。
Balanced Accuracy 等于固定七类 Macro Recall，不作为第二份独立证据。AUC 使用七维概率，zero_division=0。
每类 Precision/Recall/F1/support 见 pilot_class_metrics.csv；预测和混淆矩阵见 predictions/。
验证集被每轮 checkpoint 选择和 PCA 网格搜索反复使用，以上结果不是最终无偏测试结果；不作确认性显著性或模型优越性声明。

## 方法与实际训练

PCA + 多项逻辑回归：RGB 64×64、[0,1]、展平；仅训练集拟合 randomized PCA(max=128)，候选 [32,64,128]。
PCA 后仅用训练特征拟合 StandardScaler，L2 多项逻辑回归 C=[0.1,1,10]，class_weight=N/(7*n_c)。按验证 Macro-F1 选择，平局低维度再较小 C。
PCA 不是分类器；其输入压缩属于完整方法差异。
本次选择维度 32、C=0.1；全部候选结果见 pca_search.csv。
NumPy/Accelerate 在 M4 上出现矩阵运算浮点警告。已用 float64、非 BLAS 的逐项求和独立重建全部验证图像的选定 PCA 管线：预测类别完全一致，概率最大误差约 1.1e-5，参数均有限；详见 pca_numerical_check.json。
相关公开问题：[NumPy M4 matmul warning](https://github.com/numpy/numpy/issues/28687)。未仅通过屏蔽警告来接受结果。
ResNet18 为 `resnet18.tv_in1k`，DeiT 为非蒸馏 `deit_tiny_patch16_224.fb_in1k`（轻量 ViT 路线），Swin 为 `swin_tiny_patch4_window7_224.ms_in1k`（强 Transformer 对照，未声称当前 DermaMNIST 最优）。
三者均为公开 ImageNet-1k 权重，替换七类头。精确权重配置与 SHA256 在 outputs/audit/pretrained_weights.json 和各模型 model.json 中。
头部 2 epochs，AdamW lr=1e-3；全层微调 3 epochs，backbone lr=3e-5/head lr=3e-4，weight decay=1e-4。Pilot 阶段内恒定学习率。
类别权重只来自 Pilot training，无加权采样。水平/垂直翻转、±15°旋转，验证直接双线性 resize 224，无随机增强；均用 ImageNet mean/std。
此统一预处理不采用各权重默认的缩放后中心裁剪，偏离已记录。微调 ResNet 固定 BN 运行均值/方差，仿射参数参与训练。
有效 batch 目标 32，末尾累积按实际标签权重总和归一化。所有模型从公开预训练权重独立启动正式 Pilot；smoke 更新不进入 5 epoch 结果。
Smoke 为每阶段两个真实 microbatch，不等同于计划中更长的 100 batch 稳定性验证；后续完成的 5 个完整 epochs 提供持续训练证据。
最佳验证 checkpoint 重载后复核 Macro-F1；训练样本隔离、概率、指标和累积梯度检查见 outputs/audit/checks.json。

## 实测成本与正式预算

| model | device | total_parameters | trainable_parameters_head | trainable_parameters_finetune | microbatch | gradient_accumulation | training_wall_s | peak_sampled_rss_bytes | peak_sampled_swap_used_bytes | mps_driver_allocated_peak_bytes |
|---|---|---|---|---|---|---|---|---|---|---|
| PCA_LogReg | cpu | 1585447 | unavailable | unavailable | unavailable | unavailable | 0.7625 | 1027702784 | 0 | unavailable |
| ResNet18 | mps | 11180103 | 3591.0000 | 11180103.0000 | 16.0000 | 2.0000 | 61.6413 | 1111965696 | 0 | 1221165056.0000 |
| DeiT-Tiny | mps | 5525767 | 1351.0000 | 5525767.0000 | 8.0000 | 4.0000 | 65.5529 | 1263976448 | 0 | 575520768.0000 |
| Swin-T | mps | 27524737 | 5383.0000 | 27524737.0000 | 4.0000 | 8.0000 | 220.8228 | 1665384448 | 0 | 1372094464.0000 |

时间以秒、内存以字节计。MPS 计时边界 synchronize。训练墙钟包括训练、逐轮验证和存盘；下载/加载与 smoke 独立记录。
RSS、系统内存和 swap 采样间隔 1 秒，属于采样峰值，可能漏掉瞬时峰值；MPS 内存在训练 microbatch 采样，不是硬件峰值追踪。
系统内存并非模型独占，包含其他应用。不可获得的指标保留为空或 unavailable，未编造。
PCA 参数数量是最大 PCA 对象+选定标准化器/分类器存储的数值元素，与深度参数概念不同；训练耗时包含 9 候选搜索。

按实测阶段均值、训练图像数线性放大，9 次主训练 + ResNet18/DeiT 两次 50% 预算训练，各次 2+20 epochs 的计算估计约 7.30 小时（不含下载、调参和其他进程竞争）。规划预留 30%–60% 后约 9.49–11.68 小时；这是规划余量，不是实测置信区间或耗时保证。正式训练早停可能缩短时间；无风扇 MacBook Air 长时散热、统一内存和验证/存盘开销可能降低速度。详见 formal_runtime_estimate.csv；每轮训练按正式/试验图像数放大，验证保持同一集合，存盘等开销按每轮实测均值计入。

## 正式实验建议、风险与未完成项

在验证完整训练无 OOM 后保留当前 microbatch、梯度累积、float32 和固定清单；正式阶段按预定 2+最多20 epochs、patience=5，三种子 [0,1,2]，另两次 50% 标签预算。未在本阶段启动。
主比较仍为 DeiT-Tiny 对 ResNet18、主要指标 Macro-F1。配置锁定后统一评价 test；计划的配对病灶 bootstrap 留给正式阶段。
分组已按现有公开证据清理，但近重复漏检、病灶与患者单位不同及少数类样本有限仍是风险。
当前验证 dermatofibroma 仅 5 个病灶组，少数类指标可能大幅波动；这一限制不能靠整体 Accuracy 或更多验证调参消除。
未完成方法：无。失败与资源调整见 outputs/audit/failures.jsonl（若存在）。
完整训练成本外推假定每图像成本近似稳定；正式数据量、长时散热与其他应用占用会改变吞吐。

## 复现与来源

运行命令见 README.md；本项目没有 test 评价入口。源清单、配置和结果哈希见 artifact_hashes.json。
公开数据与权重：[MedMNIST 元数据](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)、
[病灶审计仓库](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets)、
[DeiT 模型卡](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)、
[Swin 模型卡](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k)。
