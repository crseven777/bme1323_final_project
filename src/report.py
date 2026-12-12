import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT, dump, sha
from .metrics import NAMES

OUT = ROOT / 'outputs/pilot'
MODELS = ['PCA_LogReg', 'ResNet18', 'DeiT-Tiny', 'Swin-T']
DISPLAY = {'PCA_LogReg': 'PCA + multinomial logistic regression', **{x: x for x in MODELS[1:]}}

def read_json(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default

def table(df):
    # Avoid an unpinned optional tabulate dependency.
    def fmt(x):
        if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
            return 'unavailable'
        return f'{x:.4f}' if isinstance(x, (float, np.floating)) and np.isfinite(x) else str(x)
    return '| ' + ' | '.join(df.columns) + ' |\n|' + '|'.join(['---']*len(df.columns)) + '|\n' + '\n'.join(
        '| ' + ' | '.join(fmt(x) for x in row) + ' |' for row in df.itertuples(index=False, name=None))

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 130, 'savefig.dpi': 180})
    audit = read_json(ROOT / 'outputs/audit/data_audit_report.json', {})
    env = read_json(ROOT / 'outputs/audit/environment_unsandboxed.json', {})
    reliable = audit.get('mapping_verification', {}).get('reliable', False)
    unit = 'lesion' if reliable else 'image'
    metrics = pd.read_csv(OUT / 'pilot_metrics.csv') if (OUT / 'pilot_metrics.csv').exists() else pd.DataFrame()
    runtime = pd.read_csv(OUT / 'runtime_summary.csv') if (OUT / 'runtime_summary.csv').exists() else pd.DataFrame()
    history = pd.read_csv(OUT / 'training_history.csv') if (OUT / 'training_history.csv').exists() else pd.DataFrame()
    selected = metrics[metrics.unit == unit].set_index('model') if len(metrics) else pd.DataFrame()
    results = []
    for name in MODELS:
        row = {'method': DISPLAY[name], 'unit': unit, 'status': 'pending', 'Macro-F1': np.nan,
               'Accuracy': np.nan, 'Balanced Accuracy': np.nan, 'macro OVR AUC': np.nan}
        if name in selected.index:
            row.update(status='completed', **{'Macro-F1': selected.loc[name, 'macro_f1'],
                'Accuracy': selected.loc[name, 'accuracy'], 'Balanced Accuracy': selected.loc[name, 'balanced_accuracy'],
                'macro OVR AUC': selected.loc[name, 'macro_ovr_auc']})
        results.append(row)
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT / 'pilot_result_table.csv', index=False)
    figdir = OUT / 'figures'
    if (OUT / 'pilot_train_manifest.csv').exists():
        frames = [pd.read_csv(OUT / f'pilot_{s}_manifest.csv') for s in ['train', 'val']]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, frame, label in zip(axes, frames, ['Pilot training', 'Validation']):
            image_counts = frame.label.value_counts().reindex(range(7), fill_value=0)
            ax.bar(np.arange(7)-.18 if reliable else np.arange(7), image_counts, width=.36 if reliable else .65,
                   color='#28758c', label='Images')
            if reliable:
                group_counts = frame.drop_duplicates('lesion_group').label.value_counts().reindex(range(7), fill_value=0)
                ax.bar(np.arange(7)+.18, group_counts, width=.36, color='#d89940', label='Lesion groups')
            ax.set(title=label, xticks=range(7), xticklabels=NAMES, ylabel='Count')
            ax.legend()
        fig.suptitle('Fixed seed=0 manifests; no resampling after model results')
        fig.tight_layout()
        fig.savefig(figdir / '01_class_distribution.png')
        plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))
    for i, name in enumerate(MODELS[1:]):
        h = history[history.model == name] if len(history) else pd.DataFrame()
        if len(h):
            axes[i, 0].plot(h.epoch, h.train_loss, 'o-', label='Training')
            axes[i, 0].plot(h.epoch, h.val_loss, 's-', label='Validation')
            axes[i, 1].plot(h.epoch, h.val_macro_f1, 'o-', color='#28758c')
            axes[i, 0].legend()
        else:
            for a in axes[i]:
                a.text(.5, .5, 'Training pending', ha='center', transform=a.transAxes)
        for j, a in enumerate(axes[i]):
            a.axvline(2.5, color='gray', ls='--', lw=1)
            a.set(xlabel='Epoch (1-2 head; 3-5 all layers)', title=f'{name}: '+('weighted CE' if j == 0 else f'validation {unit} Macro-F1'))
    fig.tight_layout()
    fig.savefig(figdir / '02_training_curves.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.7))
    x = np.arange(4)
    for j, metric in enumerate(['Macro-F1', 'Accuracy', 'Balanced Accuracy', 'macro OVR AUC']):
        ax.bar(x + (j-1.5)*.2, result_df[metric], width=.2, label=metric)
    ax.set(xticks=x, xticklabels=['PCA + multinomial LR', *MODELS[1:]], ylim=(0, 1), ylabel='Validation metric',
           title=f'Pilot validation ({unit} level); selected on the same validation set')
    ax.legend(ncol=2, loc='upper left')
    fig.tight_layout()
    fig.savefig(figdir / '03_validation_comparison.png')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name in zip(axes.ravel(), MODELS):
        cm = read_json(OUT / f'predictions/{name}_{unit}_confusion.json')
        if cm is not None:
            cm = np.asarray(cm)
            normalized = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
            for i in range(7):
                for j in range(7):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                            color='white' if normalized[i, j] > .55 else 'black')
        else:
            ax.text(.5, .5, 'Pending', ha='center', transform=ax.transAxes)
        ax.set(title=DISPLAY[name], xticks=range(7), yticks=range(7), xticklabels=NAMES, yticklabels=NAMES,
               xlabel='Predicted', ylabel='True')
    fig.suptitle(f'{unit.capitalize()} confusion matrices; counts over row-normalized color')
    fig.tight_layout()
    fig.savefig(figdir / '04_confusion_matrices.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in MODELS:
        if len(runtime) and name in runtime.model.values and name in selected.index:
            seconds = runtime.loc[runtime.model == name, 'training_wall_s'].iloc[0]
            score = selected.loc[name, 'macro_f1']
            ax.scatter(seconds/60, score, s=80)
            ax.annotate('PCA + multinomial LR' if name == 'PCA_LogReg' else name,
                        (seconds/60, score), xytext=(5, 6), textcoords='offset points')
    ax.set(xlabel='Measured training/selection wall time (minutes)', ylabel=f'Validation {unit} Macro-F1',
           title='Pilot performance and local cost; downloads/smoke excluded')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(figdir / '05_performance_cost.png')
    plt.close(fig)
    # Estimate full-data work, not just a 22/5 epoch extrapolation of 20% pilot.
    estimates = []
    if len(history) and (OUT / 'pilot_train_manifest.csv').exists():
        n_pilot = len(pd.read_csv(OUT / 'pilot_train_manifest.csv'))
        n_full = audit['final_counts']['train']['images']
        for name in MODELS[1:]:
            h = history[history.model == name]
            if len(h) < 5:
                continue
            head_s = h.loc[h.stage == 'head', 'train_s'].mean()
            fine_s = h.loc[h.stage == 'finetune', 'train_s'].mean()
            val_s = h.val_s.mean()
            measured_wall = float(runtime.loc[runtime.model == name, 'training_wall_s'].iloc[0])
            overhead = max(0., measured_wall-h.train_s.sum()-h.val_s.sum())/5
            full = (2*head_s + 20*fine_s)*(n_full/n_pilot) + 22*(val_s+overhead)
            half = (2*head_s + 20*fine_s)*(.5*n_full/n_pilot) + 22*(val_s+overhead)
            estimates.append({'model': name, 'pilot_train_images': n_pilot, 'formal_train_images': n_full,
                'measured_head_epoch_train_s': head_s, 'measured_finetune_epoch_train_s': fine_s,
                'measured_validation_s': val_s, 'measured_other_overhead_per_epoch_s': overhead,
                'single_2plus20_full_s': full,
                'three_seeds_full_s': 3*full, 'extra_50percent_run_s': half if name in ['ResNet18', 'DeiT-Tiny'] else 0,
                'finetune_epoch_train_min_s': h.loc[h.stage == 'finetune', 'train_s'].min(),
                'finetune_epoch_train_max_s': h.loc[h.stage == 'finetune', 'train_s'].max()})
    est = pd.DataFrame(estimates)
    est.to_csv(OUT / 'formal_runtime_estimate.csv', index=False)
    estimate_text = '尚无完整 epoch 数据，正式阶段耗时 unavailable。'
    if len(est) == 3:
        hours = (est.three_seeds_full_s.sum()+est.extra_50percent_run_s.sum())/3600
        estimate_text = (f'按实测阶段均值、训练图像数线性放大，9 次主训练 + ResNet18/DeiT 两次 50% 预算训练，'
            f'各次 2+20 epochs 的计算估计约 {hours:.2f} 小时（不含下载、调参和其他进程竞争）。'
            f'规划预留 30%–60% 后约 {hours*1.3:.2f}–{hours*1.6:.2f} 小时；这是规划余量，不是实测置信区间或耗时保证。'
            '正式训练早停可能缩短时间；无风扇 MacBook Air 长时散热、统一内存和验证/存盘开销可能降低速度。'
            '详见 formal_runtime_estimate.csv；每轮训练按正式/试验图像数放大，验证保持同一集合，存盘等开销按每轮实测均值计入。')
    completed = result_df.loc[result_df.status == 'completed', 'method'].tolist()
    pending = result_df.loc[result_df.status != 'completed', 'method'].tolist()
    sample = read_json(OUT / 'sampling_config.json', {})
    sample_train = sample.get('train_counts', {}).get('train', {})
    sample_val = sample.get('val_counts', {}).get('val', {})
    pca_selected = read_json(OUT / 'pca_selected.json', {})
    runtime_show = runtime[[c for c in ['model', 'device', 'total_parameters', 'trainable_parameters_head',
        'trainable_parameters_finetune', 'microbatch', 'gradient_accumulation', 'training_wall_s',
        'peak_sampled_rss_bytes', 'peak_sampled_swap_used_bytes', 'mps_driver_allocated_peak_bytes'] if c in runtime]] if len(runtime) else runtime
    data_text = (f'病灶映射可靠性判定：{reliable}。{audit.get("analysis_status", "审计未完成")}。'
        '按可用 lesion_id、人工确认重复对与像素重复的并查集合并为 corrected group；已知相关记录保持同组。'
        '仍不能保证未发现的同病灶图像或患者独立。' if reliable else
        '当前为 exploratory pilot，使用官方 train/validation 的固定图像子集；病灶独立性尚未可靠解决，正式独立评价仍 blocked。'
        '像素去重不能替代病灶分组。')
    report_text = f'''# DermaMNIST Pilot 预实验报告

## 实际完成状态

已完成方法：{', '.join(completed) or '无'}。未完成方法：{', '.join(pending) or '无'}。
所有数字均来自本地保存的验证预测；本阶段未运行 test 推理、测试指标、三种子正式训练或 50% 预算正式训练。
已阅读课程 PDF 第 119–125、131 页；Pilot 用于可行性证据，正式阶段仍需独立评价、主要效应不确定性和稳健性分析。

## 环境与本机可行性

项目独立 Conda 环境 `.conda`，原生 arm64 Python {env.get('python', 'unavailable').split('|')[0].strip()}。
依赖版本见 requirements-lock.txt 和 outputs/audit/conda-explicit.txt。
新环境在沙箱内 MPS=False；沙箱外 MPS={env.get('mps_available', 'unavailable')}，张量反向传播检查为 {env.get('mps_tensor_backward', {})}。
这是同一新环境的进程访问差异，不能把旧环境失败归因于硬件不支持，也未证明升级本身导致成功。
实际设备逐模型见成本表。深度模型使用 float32、单模型顺序运行；CPU 保存 uint8 数组，DataLoader workers=0。

## 数据、独立性与固定清单

{data_text}
官方 224 数据 MD5：`{audit.get('md5', 'unavailable')}`；SHA256：`{audit.get('sha256', 'unavailable')}`。
数据来自 MedMNIST 官方 224 文件，并非由默认 28 数组放大。medmnist={audit.get('medmnist_version', 'unavailable')}。
原始与清理后数量、逐类数量、映射内容核验、标签冲突和移动记录见 outputs/audit/。
抽样 seed=0，按类别约 20% {'病灶组，保留全部图像' if reliable else '官方训练图像'}；所有方法使用同一份训练/验证清单。
Pilot 训练 {sample_train.get('images', 'unavailable')} 张图像、{sample_train.get('groups', 'unavailable')} 个病灶组；验证 {sample_val.get('images', 'unavailable')} 张图像、{sample_val.get('groups', 'unavailable')} 个病灶组。
清单及配置 SHA256 保存于 sampling_config.json；不依据验证表现重新抽样。

## 四方法验证结果

{table(result_df)}

主要分析单位为 {unit}。{'同组七维概率平均后得到病灶预测，另附图像级指标。' if reliable else '仅报告图像级开发结果。'}
Balanced Accuracy 等于固定七类 Macro Recall，不作为第二份独立证据。AUC 使用七维概率，zero_division=0。
每类 Precision/Recall/F1/support 见 pilot_class_metrics.csv；预测和混淆矩阵见 predictions/。
验证集被每轮 checkpoint 选择和 PCA 网格搜索反复使用，以上结果不是最终无偏测试结果；不作确认性显著性或模型优越性声明。

## 方法与实际训练

PCA + 多项逻辑回归：RGB 64×64、[0,1]、展平；仅训练集拟合 randomized PCA(max=128)，候选 [32,64,128]。
PCA 后仅用训练特征拟合 StandardScaler，L2 多项逻辑回归 C=[0.1,1,10]，class_weight=N/(7*n_c)。按验证 Macro-F1 选择，平局低维度再较小 C。
PCA 不是分类器；其输入压缩属于完整方法差异。
本次选择维度 {pca_selected.get('dimension', 'unavailable')}、C={pca_selected.get('C', 'unavailable')}；全部候选结果见 pca_search.csv。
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

{table(runtime_show) if len(runtime_show) else 'unavailable'}

时间以秒、内存以字节计。MPS 计时边界 synchronize。训练墙钟包括训练、逐轮验证和存盘；下载/加载与 smoke 独立记录。
RSS、系统内存和 swap 采样间隔 1 秒，属于采样峰值，可能漏掉瞬时峰值；MPS 内存在训练 microbatch 采样，不是硬件峰值追踪。
系统内存并非模型独占，包含其他应用。不可获得的指标保留为空或 unavailable，未编造。
PCA 参数数量是最大 PCA 对象+选定标准化器/分类器存储的数值元素，与深度参数概念不同；训练耗时包含 9 候选搜索。

{estimate_text}

## 正式实验建议、风险与未完成项

在验证完整训练无 OOM 后保留当前 microbatch、梯度累积、float32 和固定清单；正式阶段按预定 2+最多20 epochs、patience=5，三种子 [0,1,2]，另两次 50% 标签预算。未在本阶段启动。
主比较仍为 DeiT-Tiny 对 ResNet18、主要指标 Macro-F1。配置锁定后统一评价 test；计划的配对病灶 bootstrap 留给正式阶段。
{'分组已按现有公开证据清理，但近重复漏检、病灶与患者单位不同及少数类样本有限仍是风险。' if reliable else '阻塞：可靠病灶独立性尚未建立；应以原始 HAM10000 图像生成路径复核索引或取得可信映射，再锁定正式划分。'}
当前验证 dermatofibroma 仅 5 个病灶组，少数类指标可能大幅波动；这一限制不能靠整体 Accuracy 或更多验证调参消除。
未完成方法：{', '.join(pending) or '无'}。失败与资源调整见 outputs/audit/failures.jsonl（若存在）。
完整训练成本外推假定每图像成本近似稳定；正式数据量、长时散热与其他应用占用会改变吞吐。

## 复现与来源

运行命令见 README.md；本项目没有 test 评价入口。源清单、配置和结果哈希见 artifact_hashes.json。
公开数据与权重：[MedMNIST 元数据](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)、
[病灶审计仓库](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets)、
[DeiT 模型卡](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)、
[Swin 模型卡](https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k)。
'''
    (OUT / 'pilot_report_zh.md').write_text(report_text)
    numbers = '; '.join(f'{r["method"]}: Macro-F1 {r["Macro-F1"]:.3f}, accuracy {r["Accuracy"]:.3f}'
                        for r in results if r['status'] == 'completed')
    budget_en = ('The measured epoch times were extrapolated by training-image count to nine 2+20-epoch main runs and two additional 50% label-budget runs; see formal_runtime_estimate.csv. Thermal throttling and other workloads remain sources of uncertainty.' if len(est) == 3 else 'The full experimental runtime cannot yet be estimated from complete measurements.')
    english = f'''# Pilot Project

We implemented a single-seed local feasibility pilot for seven-class DermaMNIST classification using PCA plus multinomial logistic regression, ImageNet-pretrained ResNet18, non-distilled DeiT-Tiny, and Swin-T. DeiT-Tiny represents a lightweight ViT approach; Swin-T is a strong Transformer reference, without a claim of current dataset-leading performance.

The official 224-pixel NPZ was checksum-verified. {'The supplied index mapping was checked against image content and labels. Available lesion IDs, confirmed duplicate pairs, and exact-pixel duplicates were grouped before applying training-over-validation-over-test priority. Approximately 20% of training lesion groups were sampled within class, retaining all their images. Validation predictions were averaged within lesion group.' if reliable else 'Lesion-independent mapping could not be fully validated. We therefore used a fixed class-stratified 20% sample of official training images and official validation, marking all results exploratory and image-level. Independent formal evaluation remains blocked.'} All methods shared seed-0 manifests. No test performance was computed.

Deep models used two head-training epochs followed by three full-parameter fine-tuning epochs, weighted cross-entropy, AdamW, float32, and an effective batch near 32. ResNet batch-normalization running statistics were fixed. GPU availability was confirmed by an MPS backward pass outside the restricted process; restricted-process failure was recorded separately. Actual per-model devices, parameter counts, epoch times, and sampled memory are recorded.

Completed validation results ({unit} level): {numbers or 'none yet'}. Pending methods: {', '.join(pending) or 'none'}. Per-class metrics, probability-based macro OVR AUC, confusion matrices, training curves, and checkpoint recovery checks accompany completed runs.

{budget_en} Validation was repeatedly used for model selection, so these are feasibility results rather than unbiased test estimates or confirmatory superiority evidence. The extended study retains the pre-specified DeiT-versus-ResNet comparison, independent grouped evaluation, uncertainty estimation, and a label-budget robustness check.
'''
    assert len(english.split()) <= 410
    (OUT / 'pilot_proposal_summary_en.md').write_text(english)
    hashes = {str(p.relative_to(ROOT)): sha(p) for folder in ['configs', 'src', 'outputs/pilot']
              for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in ['.py', '.yaml', '.csv', '.md', '.json']
              and p.name != 'artifact_hashes.json'}
    hashes['run_pilot.py'] = sha(ROOT / 'run_pilot.py')
    dump(OUT / 'artifact_hashes.json', hashes)
    print(table(result_df), flush=True)
    print(estimate_text, flush=True)
