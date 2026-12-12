"""Report the completed PCA stage and estimate (never launch) the next model."""
import json
import numpy as np
import pandas as pd
from .common import ROOT, dump, sha
from .main_protocol import MAIN, config
from .metrics import NAMES

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = json.loads((MAIN / 'PCA_LogReg_stage_summary.json').read_text())
    assert summary['status'] == 'completed'
    preflight = json.loads((MAIN / 'preflight/data_checks.json').read_text())
    h = pd.read_csv(ROOT / 'outputs/pilot/training_history.csv')
    h = h[h.model == 'ResNet18']
    rt = pd.read_csv(ROOT / 'outputs/pilot/runtime_summary.csv')
    rt = rt[rt.model == 'ResNet18'].iloc[0]
    n_full = len(pd.read_csv(MAIN / 'train_manifest.csv'))
    pilot_n = len(pd.read_csv(ROOT / 'outputs/pilot/pilot_train_manifest.csv'))
    ratio = n_full/pilot_n
    head_s = float(h.loc[h.stage == 'head', 'train_s'].mean())
    fine_s = float(h.loc[h.stage == 'finetune', 'train_s'].mean())
    val_s = float(h.val_s.mean())
    overhead = max(0., float(rt.training_wall_s)-h.train_s.sum()-h.val_s.sum())/len(h)
    load_s = float(rt.load_download_s)
    cfg = config()
    epochs = cfg['head_epochs']+cfg['finetune_epochs']
    single = ratio*(cfg['head_epochs']*head_s+cfg['finetune_epochs']*fine_s)+epochs*(val_s+overhead)+load_s
    estimate = {'next_stage': 'ResNet18', 'status': 'awaiting_user_start', 'seeds': cfg['seeds'],
        'basis': 'ResNet18 Pilot phase-specific measured times; scale training by 8055/1605; same validation; overhead from Pilot wall residual; include cached weight load per seed',
        'full_train_images': n_full, 'pilot_train_images': pilot_n, 'train_image_ratio': ratio,
        'measured_head_epoch_train_s': head_s, 'measured_finetune_epoch_train_s': fine_s,
        'measured_validation_epoch_s': val_s, 'measured_other_overhead_per_epoch_s': overhead,
        'measured_cached_load_s': load_s, 'head_epochs': cfg['head_epochs'], 'max_finetune_epochs': cfg['finetune_epochs'],
        'single_seed_max_epoch_budget_s': single, 'three_seed_max_epoch_budget_s': single*3,
        'single_seed_planning_reserve_30_to_60pct_s': [single*1.3, single*1.6],
        'three_seed_planning_reserve_30_to_60pct_s': [single*3*1.3, single*3*1.6],
        'measured_finetune_epoch_train_range_s': [float(h.loc[h.stage == 'finetune', 'train_s'].min()),
                                                float(h.loc[h.stage == 'finetune', 'train_s'].max())],
        'uncertainty': 'Early stopping can shorten runs; fanless sustained thermals, filesystem cost and other workloads can slow runs. Reserve is a planning assumption, not a confidence interval or guaranteed runtime.',
        'excluded': ['new implementation/preflight checks', 'new downloads', 'test evaluation', 'bootstrap', 'final report'],
        'pilot_history_sha256': sha(ROOT / 'outputs/pilot/training_history.csv'),
        'pilot_runtime_sha256': sha(ROOT / 'outputs/pilot/runtime_summary.csv')}
    dump(MAIN / 'next_stage_estimate.json', estimate)
    (MAIN / 'figures').mkdir(exist_ok=True)
    search = pd.read_csv(MAIN / 'pca_search.csv')
    grid = search.pivot(index='dimension', columns='C', values='validation_lesion_macro_f1').sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(grid.values, vmin=0, vmax=1, cmap='Blues')
    for i in range(len(grid)):
        for j in range(len(grid.columns)):
            ax.text(j, i, f'{grid.iloc[i,j]:.4f}', ha='center', va='center')
    ax.set(xticks=range(len(grid.columns)), xticklabels=grid.columns, yticks=range(len(grid)), yticklabels=grid.index,
           xlabel='Logistic regression C', ylabel='PCA dimension', title='Formal PCA + multinomial LR: validation lesion Macro-F1')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(MAIN / 'figures/PCA_LogReg_grid.png', dpi=180)
    plt.close(fig)
    cm = np.asarray(json.loads((MAIN / 'predictions/PCA_LogReg_seed0_validation_lesion_confusion.json').read_text()))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm/np.maximum(cm.sum(1, keepdims=True), 1), vmin=0, vmax=1, cmap='Blues')
    for i in range(7):
        for j in range(7):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    color='white' if cm[i,j]/max(1, cm[i].sum()) > .55 else 'black')
    ax.set(xticks=range(7), xticklabels=NAMES, yticks=range(7), yticklabels=NAMES,
           xlabel='Predicted', ylabel='True', title='Formal PCA + multinomial LR: validation lesions')
    fig.tight_layout()
    fig.savefig(MAIN / 'figures/PCA_LogReg_validation_confusion.png', dpi=180)
    plt.close(fig)
    primary = next(m for m in summary['metrics'] if m['unit'] == 'lesion')
    image = next(m for m in summary['metrics'] if m['unit'] == 'image')
    costs = summary['runtime']
    checks = summary['numerical_checks']
    content = f'''# 正式实验阶段 1：PCA＋多项逻辑回归

## 本阶段

已完成完整 training 上的一次 seed=0 统计基线实验：共享 randomized PCA(max=128)，三个维度 × 三个 C，共九组配置。选中 **d={summary['selected_dimension']}、C={summary['selected_C']}**。
PCA 不使用 epochs，最佳 epoch 不适用；不重复三个确定性种子。实际训练设备为 CPU，MPS 仅用于环境诊断。
正式训练 {preflight['counts']['train']['images']} 张图像／{preflight['counts']['train']['groups']} 组，验证 {preflight['counts']['val']['images']} 张／{preflight['counts']['val']['groups']} 组。
原始 224 NPZ、缓存像素、索引映射、病灶合并和划分优先级已重新核验；未生成 test 预测或指标。

## 真实验证结果

| 分析单位 | n | Macro-F1 | Accuracy | Balanced Accuracy | macro OVR AUC |
|---|---:|---:|---:|---:|---:|
| 病灶组（主要） | {primary['n']} | {primary['macro_f1']:.6f} | {primary['accuracy']:.6f} | {primary['balanced_accuracy']:.6f} | {primary['macro_ovr_auc']:.6f} |
| 图像（辅助） | {image['n']} | {image['macro_f1']:.6f} | {image['accuracy']:.6f} | {image['balanced_accuracy']:.6f} | {image['macro_ovr_auc']:.6f} |

逐类指标：class_metrics.csv；九组搜索：pca_search.csv；概率和混淆矩阵：predictions/。
最佳完整管线：{summary['best_checkpoint']}。
可恢复搜索状态：{summary['resume_checkpoint']}；恢复单位为已完成候选，不能在中断的单次 LBFGS 迭代中精确续训。

## 实际成本和检查

- 图像预处理＋PCA＋九组拟合／验证＋checkpoint 存盘：{costs['training_selection_wall_s']:.3f} 秒。
- 重载和独立数值／指标检查：{costs['checkpoint_load_and_checks_s']:.3f} 秒。
- 阶段训练及检查墙钟（不含前置审计、图表和报告）：{costs['stage_wall_s']:.3f} 秒。
- 前置数据审计：{preflight['preflight_wall_s']:.3f} 秒，单独计时。
- 采样峰值 RSS：{costs['peak_sampled_rss_bytes']/2**30:.3f} GiB；系统已用内存峰值：{costs['peak_sampled_system_used_bytes']/2**30:.3f} GiB。
- 采样 swap 峰值：{costs['peak_sampled_swap_used_bytes']} 字节。CPU 统计基线的 microbatch／梯度累积／MPS 训练内存均不适用。
- 内存采样间隔 1 秒，不能代表瞬时硬件峰值；系统内存包含其他应用。
- 全部九组收敛，checkpoint 重载通过；PCA 和标准化器仅拟合 {checks['pca_fitted_rows']} 行正式训练数据。
- 独立 float64 非 BLAS 复核全部验证概率，最大误差 {checks['nonBLAS_float64_all_val_probability_max_abs_error']:.3g}，预测类别完全一致。
- 拟合矩检查：PCA 基正交误差 {checks['orthogonality_max_abs_error']:.3g}，前八分量训练方差相对误差 {checks['first8_train_projection_variance_max_relative_error']:.3g}。
- 数值警告保留于 PCA_LogReg_warnings.json；没有声称完成独立的非 BLAS randomized SVD 全过程重拟合。

## 下一阶段及预计耗时

下一阶段为 **ResNet18 主实验，seed=0、1、2**，每个 seed 头部 2 轮＋全层最多 20 轮，微调 patience=5，16×2 累积、float32。
依据 ResNet18 自身 Pilot：头部训练 {head_s:.3f} 秒/轮，全层训练 {fine_s:.3f} 秒/轮，验证 {val_s:.3f} 秒/轮；训练时间按 {n_full}/{pilot_n}={ratio:.4f} 放大，另计验证、存盘等实测开销和缓存权重加载。
公式：每 seed = ({cfg['head_epochs']}×头部训练 + {cfg['finetune_epochs']}×全层训练)×图像数比例 + {epochs}×(验证 + 其他轮次开销) + 加载。

按最多 20 轮微调预算，单 seed 约 **{single/60:.1f} 分钟**，三个 seed 合计约 **{single*3/60:.1f} 分钟**。
加入 30%–60% 规划余量：单 seed **{single*1.3/60:.1f}–{single*1.6/60:.1f} 分钟**，整个模型约 **{single*3*1.3/60:.1f}–{single*3*1.6/60:.1f} 分钟**。
这不是置信区间或耗时保证。早停可能缩短；无风扇电脑长时散热、其他应用占用和存盘会改变速度。估计不含下一阶段代码准备、环境检查、下载、test 或统计分析。

## 当前状态与剩余限制

本阶段已完成，训练进程已退出；下一阶段尚未启动，等待你决定开始时间。
没有后台模型队列或定时任务。ResNet18 及其余阶段均为 awaiting_user_start。
阶段入口目前只开放 PCA；收到下一模型启动指令后再实现、检查对应深度正式入口，不会调用 Pilot 五轮入口替代正式实验。
现有校正病灶组互斥，患者独立性及未知近重复仍未建立；验证少数类病灶很少，且用于九组选择，结果不作为最终 test 结论。
'''
    (MAIN / 'PCA_LogReg_report_zh.md').write_text(content)
    return estimate
