# DermaMNIST 正式实验报告

## 方法和评价单位

比较 PCA＋多项逻辑回归、ResNet18、非蒸馏 DeiT-Tiny（轻量 ViT 路线）及 Swin-T（强 Transformer 对照）。深度模型从固定 ImageNet-1k 权重开始，三个种子；两轮头部训练后最多二十轮全层微调，validation 病灶级 Macro-F1 选 checkpoint。
正式清单及统计方案由 protocol_lock.json 锁定。已知校正病灶组在三集合间互斥，病灶概率为同组图像概率平均。患者独立性及未知重复仍未建立。

## 锁定后的测试结果

| model | budget | unit | seeds | n | macro_f1_mean | macro_f1_sd | accuracy_mean | accuracy_sd | balanced_accuracy_mean | balanced_accuracy_sd | macro_ovr_auc_mean | macro_ovr_auc_sd | macro_f1_ci_lower | macro_f1_ci_upper | mean_training_wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PCA_LogReg | full | lesion | 1 | 1149 | 0.35000 | unavailable | 0.66406 | unavailable | 0.45221 | unavailable | 0.86156 | unavailable | 0.31241 | 0.38764 | 2.37749 |
| ResNet18 | full | lesion | 3 | 1149 | 0.76202 | 0.02130 | 0.90484 | 0.00266 | 0.77097 | 0.02170 | 0.98429 | 0.00099 | 0.71275 | 0.80542 | 786.45612 |
| DeiT-Tiny | full | lesion | 3 | 1149 | 0.78106 | 0.02963 | 0.91152 | 0.01182 | 0.79800 | 0.02311 | 0.98819 | 0.00171 | 0.73536 | 0.82382 | 948.28859 |
| Swin-T | full | lesion | 3 | 1149 | 0.81093 | 0.01361 | 0.91181 | 0.00740 | 0.85552 | 0.01137 | 0.99176 | 0.00097 | 0.77385 | 0.84744 | 1934.41845 |

完整逐种子／图像级结果见 final_metrics.csv，逐类结果见 final_class_metrics.csv。Balanced Accuracy 等价于 Macro Recall；AUC 使用七维概率。
深度模型指标按三个种子分别计算，报告其均值与标准差（SD）。

## 主要效应与不确定性

预先指定 DeiT-Tiny − ResNet18 的三组对应 seed 差值均值为 **0.01904**，病灶配对分层 bootstrap 95% CI **[-0.02030, 0.05895]**。
2000 次抽样在真实类别内进行，同一次抽样复用于全部模型和种子。CI 量化已训练模型条件下病灶抽样不确定性；训练随机性由逐 seed 指标及 SD 描述。
区间包含零，当前证据不足以确认主要比较存在稳定优势。
次要比较作描述性效应量与区间汇总。

## 50% 标签预算稳健性

| comparison | estimate | ci_lower | ci_upper | repeats | role |
|---|---|---|---|---|---|
| robustness_delta100_seed0 | -0.01214 | -0.06479 | 0.03844 | 2000 | descriptive |
| robustness_delta50_seed0 | 0.14664 | 0.07856 | 0.21023 | 2000 | descriptive |
| robustness_change_delta50_minus_delta100_seed0 | 0.15879 | 0.06832 | 0.24586 | 2000 | descriptive |

仅 ResNet18 和 DeiT-Tiny、seed=0，50% 按训练病灶分层固定抽样，组内图像全部保留，类别权重重算，validation/test 不变。其结果不用于概括三种子稳健性。

## 成本、限制和复现

| model | seed | budget | device_name | training_wall_s | cuda_peak_allocated_bytes | cuda_peak_reserved_bytes |
|---|---|---|---|---|---|---|
| PCA_LogReg | 0 | full | Mac CPU | 2.37749 | unavailable | unavailable |
| ResNet18 | 0 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 761.40250 | 638388736 | 786432000 |
| ResNet18 | 1 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 707.19377 | 638388736 | 786432000 |
| ResNet18 | 2 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 890.77209 | 638388736 | 786432000 |
| DeiT-Tiny | 0 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 793.45169 | 408339456 | 432013312 |
| DeiT-Tiny | 1 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 868.97656 | 408339456 | 432013312 |
| DeiT-Tiny | 2 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 1182.43753 | 408339456 | 432013312 |
| Swin-T | 0 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 1638.28126 | 972065792 | 1035993088 |
| Swin-T | 1 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 2401.48741 | 972065792 | 1035993088 |
| Swin-T | 2 | full | NVIDIA GeForce RTX 4060 Laptop GPU | 1763.48670 | 972065792 | 1035993088 |
| ResNet18 | 0 | half | NVIDIA GeForce RTX 4060 Laptop GPU | 222.67141 | 639666688 | 769654784 |
| DeiT-Tiny | 0 | half | NVIDIA GeForce RTX 4060 Laptop GPU | 576.75838 | 408339456 | 476053504 |

PCA 在 Mac CPU 拟合，深度模型在 Ubuntu CUDA 电脑执行，成本不可解释为同一硬件上的算法效率排名。下载、加载和最终重载开销分别保存；CUDA 计时边界同步，RSS/swap 为采样指标。
少数类病灶有限，bootstrap 不能修复样本代表性或未知病灶/患者相关性；模型规模和预训练配方不同，架构比较不构成注意力机制的因果效应。
全部训练与模型选择完成后统一锁定最优 checkpoint，再进行 test 评价。权重、环境、统计实现与输出哈希已归档；驱动变化记录于 test_execution_warnings.json。
