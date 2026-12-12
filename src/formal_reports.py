"""Validation-stage summaries, evidence-based ETA, final tables and scientific figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,sha
from .formal_runtime import MAIN,MODELS,STAGES,atomic_json,configuration,read,run_paths,stage_name
from .metrics import NAMES

def table(df):
    def text(x):
        if x is None or (isinstance(x,(float,np.floating)) and not np.isfinite(x)):
            return 'unavailable'
        if isinstance(x,(float,np.floating)):
            return str(int(x)) if float(x).is_integer() else f'{x:.5f}'
        return str(x)
    return '| '+' | '.join(df.columns)+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+ '\n'.join(
        '| '+' | '.join(text(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def epoch_eta(history,model,budget,seed):
    cfg = configuration()
    head = [r['train_s']+r['val_s']+r.get('checkpoint_s',0) for r in history if r['stage'] == 'head']
    fine = [r['train_s']+r['val_s']+r.get('checkpoint_s',0) for r in history if r['stage'] == 'finetune']
    if not fine:
        print('ETA: full-parameter CUDA epoch has not yet been measured; full-run ETA unavailable.',flush=True)
        return
    remaining = max(0,cfg['head_epochs']-len(head))*np.mean(head)+max(0,cfg['finetune_epochs']-len(fine))*np.mean(fine)
    print(f'ETA from this model/device: seed {seed}, remaining maximum-epoch budget ~{remaining/60:.1f} min; early stopping may shorten it.',flush=True)

def next_estimate(next_stage):
    if next_stage is None or next_stage == 'test_statistics':
        return {'next_stage':next_stage,'available':False,'reason':'Final inference/statistics not timed on the destination yet.'}
    budget = 'half' if next_stage.endswith('_50pct') else 'full'
    model = next_stage.removesuffix('_50pct')
    # Only use this model's actual CUDA epoch data, never a guessed M4 speed multiplier.
    source = None
    for b in [budget,'full']:
        for seed in [0,1,2]:
            path = run_paths(model,seed,b)[0]/'training_history.csv'
            if path.exists():
                h = pd.read_csv(path)
                if set(h.stage) >= {'head','finetune'}:
                    source = (h,b,path)
                    break
        if source:
            break
    if not source:
        return {'next_stage':next_stage,'available':False,
            'reason':'No full CUDA epoch measured for the next model. M4 timings are not converted by an assumed GPU multiplier.'}
    h,source_budget,path = source
    cfg = configuration()
    n_target = len(pd.read_csv(ROOT/'outputs/robustness/train_50pct_manifest.csv')) if budget == 'half' else len(pd.read_csv(MAIN/'train_manifest.csv'))
    n_source = len(pd.read_csv(ROOT/'outputs/robustness/train_50pct_manifest.csv')) if source_budget == 'half' else len(pd.read_csv(MAIN/'train_manifest.csv'))
    head = h[h.stage == 'head'].train_s.mean()*n_target/n_source
    fine = h[h.stage == 'finetune'].train_s.mean()*n_target/n_source
    val = h.val_s.mean()
    checkpoint = h.checkpoint_s.mean()
    per_seed = 2*head+20*fine+22*(val+checkpoint)
    seeds = 1 if budget == 'half' else 3
    return {'next_stage':next_stage,'available':True,'source':str(path.relative_to(ROOT)),
        'single_seed_max_epoch_s':per_seed,'stage_max_epoch_s':per_seed*seeds,
        'planning_reserve_30_to_60pct_s':[per_seed*seeds*1.3,per_seed*seeds*1.6],
        'scope':'Measured train/validation/checkpoint epochs, scaled by training images; excludes load/download/preflight; early stopping and thermals uncertain.'}

def stage_report(model,budget):
    cfg = configuration()
    seeds = cfg['seeds'] if budget == 'full' else [0]
    rows,runtimes = [],[]
    for seed in seeds:
        path = run_paths(model,seed,budget)[0]/'result.json'
        if not path.exists():
            continue
        result = read(path)
        metric = next(m for m in result['metrics'] if m['unit'] == 'lesion')
        rows.append({'seed':seed,'epochs':result['epochs'],'best_epoch':result['best_epoch'],
            **{k:metric[k] for k in ['macro_f1','accuracy','balanced_accuracy','macro_ovr_auc']}})
        runtimes.append(result['runtime'])
    df = pd.DataFrame(rows)
    if len(df) == 3:
        mean,sd = {'seed':'mean'},{'seed':'SD (ddof=1)'}
        for key in ['macro_f1','accuracy','balanced_accuracy','macro_ovr_auc']:
            mean[key],sd[key] = df[key].mean(),df[key].std(ddof=1)
        shown = pd.concat([df,pd.DataFrame([mean,sd])],ignore_index=True)
    else:
        shown = df
    stage = stage_name(model,budget)
    complete = len(rows) == len(seeds)
    next_stage = STAGES[STAGES.index(stage)+1] if complete and STAGES.index(stage)+1 < len(STAGES) else stage
    estimate = next_estimate(next_stage)
    folder = MAIN/'stages'
    folder.mkdir(exist_ok=True)
    atomic_json(folder/f'{stage}_summary.json',{'stage':stage,'status':'completed' if complete else 'partial',
        'results':rows,'runtime':runtimes,'next_stage':estimate,'automatic_next_stage':False})
    costs = pd.DataFrame(runtimes)
    if len(costs):
        costs = costs[[k for k in ['seed','device_name','training_wall_s','load_pretrained_s','final_restore_validation_s',
            'microbatch','gradient_accumulation','peak_sampled_rss_bytes','peak_sampled_swap_used_bytes',
            'cuda_peak_allocated_bytes','cuda_peak_reserved_bytes'] if k in costs]]
    text = f'''# {stage} 阶段结果

## 本阶段

状态：{'completed' if complete else 'partial'}。只执行本模型的请求种子；后续模型没有启动。

## 真实验证结果（病灶级）

{table(shown)}

## 实际成本

{table(costs)}

秒与字节为原始单位。累计训练墙钟不含中断等待和下载；验证和 checkpoint 写入包含在训练墙钟内，最终重载复核单列。内存为采样或 CUDA allocator 峰值，非整卡硬件峰值。
每个 seed 的概率、逐类指标、混淆矩阵与结果哈希位于对应 outputs/*/runs/{model}/seed*/。

## 下一阶段及预计耗时

```json
{json.dumps(estimate,ensure_ascii=False,indent=2)}
```

如果下一模型尚无 CUDA epoch 实测，时间记为 unavailable。早停可能缩短，持续散热和其他负载可能延长。没有将 Mac 时间按未经验证的倍数换算。

## 当前状态

本阶段计算已结束。运行脚本记录进程退出后，可手动启动下一阶段：{next_stage}。
'''
    (folder/f'{stage}_report_zh.md').write_text(text)
    print(table(shown),flush=True)
    print('NEXT STAGE (NOT STARTED):',json.dumps(estimate,ensure_ascii=False,default=float),flush=True)
    return estimate

def final_report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lock = read(MAIN/'test_checkpoint_lock.json')
    summary = pd.read_csv(MAIN/'final_metrics_summary.csv')
    metrics = pd.read_csv(MAIN/'final_metrics.csv')
    classes = pd.read_csv(MAIN/'final_class_metrics.csv')
    intervals = pd.read_csv(MAIN/'bootstrap/paired_macro_f1_summary.csv')
    main = summary[(summary.budget == 'full')&(summary.unit == 'lesion')].copy()
    order = ['PCA_LogReg',*MODELS]
    main = main.set_index('model').loc[order].reset_index()
    interval_map = intervals.set_index('comparison')
    main['macro_f1_ci_lower'] = [interval_map.loc[f'main_{m}_MacroF1','ci_lower'] for m in main.model]
    main['macro_f1_ci_upper'] = [interval_map.loc[f'main_{m}_MacroF1','ci_upper'] for m in main.model]
    runtimes = []
    pca_runtime = pd.read_csv(MAIN/'runtime_summary.csv').iloc[0].to_dict()
    runtimes.append({'model':'PCA_LogReg','seed':0,'budget':'full','device_name':'Mac CPU',
                     'training_wall_s':pca_runtime['training_selection_wall_s']})
    for entry in lock['runs']:
        runtimes.append(read(run_paths(entry['model'],entry['seed'],entry['budget'])[0]/'runtime.json'))
    runtime = pd.DataFrame(runtimes)
    runtime.to_csv(MAIN/'final_runtime.csv',index=False)
    main['mean_training_wall_s'] = [runtime[(runtime.model == m)&(runtime.budget == 'full')].training_wall_s.mean() for m in main.model]
    main.to_csv(MAIN/'main_result_table.csv',index=False)
    figdir = MAIN/'figures/final'
    figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figdir/name,dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for ax,split in zip(axes,['train','val','test']):
        f = pd.read_csv(MAIN/f'{split}_manifest.csv')
        x = np.arange(7)
        ax.bar(x-.18,f.label.value_counts().reindex(x,fill_value=0),width=.36,label='Images')
        ax.bar(x+.18,f.drop_duplicates('lesion_group').label.value_counts().reindex(x,fill_value=0),width=.36,label='Lesions')
        ax.set(title=split,xticks=x,xticklabels=NAMES,ylabel='Count')
        ax.legend()
    save(fig,'01_class_distribution.png')
    fig,axes = plt.subplots(3,2,figsize=(12,11))
    for i,model in enumerate(MODELS):
        for seed in [0,1,2]:
            h = pd.read_csv(run_paths(model,seed)[0]/'training_history.csv')
            line = axes[i,0].plot(h.epoch,h.train_loss,label=f'seed {seed} train')[0]
            axes[i,0].plot(h.epoch,h.val_loss,'--',color=line.get_color(),label=f'seed {seed} val')
            axes[i,1].plot(h.epoch,h.val_macro_f1,label=f'seed {seed}')
        for j in [0,1]:
            axes[i,j].axvline(2.5,color='gray',ls=':',lw=1)
            axes[i,j].set(title=f'{model}: '+('weighted CE' if j == 0 else 'validation lesion Macro-F1'),xlabel='Epoch')
            axes[i,j].legend(fontsize=8,ncol=2 if j == 0 else 1)
    save(fig,'02_training_curves.png')
    fig,ax = plt.subplots(figsize=(9,5))
    x = np.arange(4)
    y = main.macro_f1_mean.values
    ax.bar(x,y,color=['#777777','#28758c','#d19435','#854b90'])
    # Percentile intervals need not contain the original point; draw endpoints directly.
    ax.vlines(x,main.macro_f1_ci_lower,main.macro_f1_ci_upper,color='black')
    ax.scatter(x,main.macro_f1_ci_lower,marker='_',color='black')
    ax.scatter(x,main.macro_f1_ci_upper,marker='_',color='black')
    ax.set(xticks=x,xticklabels=['PCA + multinomial LR',*MODELS],ylabel='Test lesion Macro-F1',ylim=(0,1),
           title='Main experiment: seed means and lesion bootstrap intervals')
    save(fig,'03_test_performance.png')
    effects = intervals[intervals.comparison.isin(['main_DeiT-Tiny_minus_ResNet18','main_Swin-T_minus_ResNet18','main_Swin-T_minus_DeiT-Tiny'])]
    fig,ax = plt.subplots(figsize=(9,4))
    for i,row in enumerate(effects.itertuples()):
        ax.hlines(i,row.ci_lower,row.ci_upper,color='#28758c')
        ax.plot(row.estimate,i,'o',color='#28758c')
    ax.axvline(0,color='gray',ls='--')
    ax.set(yticks=range(len(effects)),yticklabels=effects.comparison.str.removeprefix('main_'),
           xlabel='Delta test lesion Macro-F1 (paired 95% CI)',title='Primary comparison: DeiT-Tiny minus ResNet18')
    save(fig,'04_paired_effects.png')
    fig,axes = plt.subplots(2,2,figsize=(10,9))
    for ax,model in zip(axes.ravel(),order):
        cm = np.asarray(read(MAIN/f'test/{model}_full_seed0/test_lesion_confusion.json'))
        ax.imshow(cm/np.maximum(cm.sum(1,keepdims=True),1),vmin=0,vmax=1,cmap='Blues')
        for i in range(7):
            for j in range(7):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,
                        color='white' if cm[i,j]/max(1,cm[i].sum())>.55 else 'black')
        ax.set(title=f'{model}, seed 0',xticks=range(7),xticklabels=NAMES,yticks=range(7),yticklabels=NAMES,xlabel='Predicted',ylabel='True')
    save(fig,'05_confusion_seed0.png')
    fig,ax = plt.subplots(figsize=(10,5))
    for model in order:
        c = classes[(classes.model == model)&(classes.budget == 'full')&(classes.unit == 'lesion')]
        ax.plot(range(7),c.groupby('label').f1.mean().reindex(range(7)),'o-',label=model)
    ax.set(xticks=range(7),xticklabels=NAMES,ylabel='Test per-class F1 (seed mean)',ylim=(0,1))
    ax.legend()
    save(fig,'06_per_class.png')
    fig,ax = plt.subplots(figsize=(9,5))
    for row in main.itertuples():
        ax.scatter(row.mean_training_wall_s/60,row.macro_f1_mean)
        ax.annotate(row.model+(' (Mac CPU)' if row.model == 'PCA_LogReg' else ' (CUDA)'),
                    (row.mean_training_wall_s/60,row.macro_f1_mean),xytext=(4,5),textcoords='offset points')
    ax.margins(.25)
    ax.set(xlabel='Mean training/selection wall time per seed (minutes)',ylabel='Test lesion Macro-F1',
           title='Test lesion Macro-F1 and training time by device')
    save(fig,'07_performance_cost.png')
    fig,ax = plt.subplots(figsize=(7,4))
    for i,model in enumerate(MODELS[:2]):
        values = [metrics[(metrics.model == model)&(metrics.budget == b)&(metrics.seed == 0)&(metrics.unit == 'lesion')].macro_f1.iloc[0] for b in ['half','full']]
        ax.plot([50,100],values,'o-',label=model)
    ax.set(xticks=[50,100],xlabel='Training lesion label budget (%)',ylabel='Test lesion Macro-F1, seed 0')
    ax.legend()
    save(fig,'08_label_budget.png')
    primary = interval_map.loc['main_DeiT-Tiny_minus_ResNet18']
    text = f'''# DermaMNIST 正式实验报告

## 方法和评价单位

比较 PCA＋多项逻辑回归、ResNet18、非蒸馏 DeiT-Tiny（轻量 ViT 路线）及 Swin-T（强 Transformer 对照）。深度模型从固定 ImageNet-1k 权重开始，三个种子；两轮头部训练后最多二十轮全层微调，validation 病灶级 Macro-F1 选 checkpoint。
正式清单及统计方案由 protocol_lock.json 锁定。已知校正病灶组在三集合间互斥，病灶概率为同组图像概率平均。患者独立性及未知重复仍未建立。

## 锁定后的测试结果

{table(main)}

完整逐种子／图像级结果见 final_metrics.csv，逐类结果见 final_class_metrics.csv。Balanced Accuracy 等价于 Macro Recall；AUC 使用七维概率。
深度模型指标按三个种子分别计算，报告其均值与标准差（SD）。

## 主要效应与不确定性

预先指定 DeiT-Tiny − ResNet18 的三组对应 seed 差值均值为 **{primary.estimate:.5f}**，病灶配对分层 bootstrap 95% CI **[{primary.ci_lower:.5f}, {primary.ci_upper:.5f}]**。
2000 次抽样在真实类别内进行，同一次抽样复用于全部模型和种子。CI 量化已训练模型条件下病灶抽样不确定性；训练随机性由逐 seed 指标及 SD 描述。
{'区间包含零，当前证据不足以确认主要比较存在稳定优势。' if primary.ci_lower <= 0 <= primary.ci_upper else '区间未包含零，方向见点估计；结论限于该数据、预训练与训练协议。'}
次要比较作描述性效应量与区间汇总。

## 50% 标签预算稳健性

{table(intervals[intervals.comparison.str.startswith('robustness_')])}

仅 ResNet18 和 DeiT-Tiny、seed=0，50% 按训练病灶分层固定抽样，组内图像全部保留，类别权重重算，validation/test 不变。其结果不用于概括三种子稳健性。

## 成本、限制和复现

{table(runtime[[c for c in ['model','seed','budget','device_name','training_wall_s','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes'] if c in runtime]])}

PCA 在 Mac CPU 拟合，深度模型在 Ubuntu CUDA 电脑执行，成本不可解释为同一硬件上的算法效率排名。下载、加载和最终重载开销分别保存；CUDA 计时边界同步，RSS/swap 为采样指标。
少数类病灶有限，bootstrap 不能修复样本代表性或未知病灶/患者相关性；模型规模和预训练配方不同，架构比较不构成注意力机制的因果效应。
全部训练与模型选择完成后统一锁定最优 checkpoint，再进行 test 评价。权重、环境、统计实现与输出哈希已归档；驱动变化记录于 test_execution_warnings.json。
'''
    (MAIN/'main_report_zh.md').write_text(text)
    result_text = '; '.join(f'{r.model}: {r.macro_f1_mean:.3f}' for r in main.itertuples())
    english = f'''# Formal experiment summary

We benchmarked PCA plus multinomial logistic regression, ImageNet-pretrained ResNet18, non-distilled DeiT-Tiny, and Swin-T on seven-class DermaMNIST. DeiT-Tiny represents a lightweight ViT approach; Swin-T is a strong Transformer reference. Known corrected lesion groups were kept disjoint across training, validation, and test. Validation selected checkpoints; test inference followed a lock of all main and robustness checkpoints.

Deep models used three seeds, two head-training epochs and up to twenty full-parameter fine-tuning epochs, cosine learning rates, weighted cross-entropy, and validation-based early stopping. Within-lesion image probabilities were averaged before classification. Main test lesion Macro-F1 values, averaged across seeds for deep models, were {result_text}.

The pre-specified seed-mean DeiT-Tiny-minus-ResNet18 Macro-F1 difference was {primary.estimate:.4f}, with paired class-stratified lesion-bootstrap 95% CI [{primary.ci_lower:.4f}, {primary.ci_upper:.4f}]. The same resampled lesions were used across models and seeds for 2,000 replicates. These intervals describe lesion sampling conditional on trained models; training variability is reported separately as seed SD.

A fixed 50% training-lesion budget was evaluated for ResNet18 and DeiT-Tiny at seed zero. Per-class metrics, probability-based macro OVR AUC, confusion matrices and costs accompany the results. PCA training cost was measured on Mac CPU and neural training cost on Ubuntu CUDA, precluding a controlled hardware-efficiency ranking. Limited minority-class support, unknown patient independence, remaining unidentified duplicates, and differences in model size and pretraining restrict generalization and causal interpretations.
'''
    if len(english.split()) > 400:
        raise RuntimeError('English summary exceeds the word budget.')
    (MAIN/'experiment_summary_en.md').write_text(english)
    atomic_json(MAIN/'final_report_artifacts.json',{'test_lock_sha256':sha(MAIN/'test_checkpoint_lock.json'),
        'report_source_sha256':{'src/formal_reports.py':sha(Path(__file__).resolve())},
        'files':{str(p.relative_to(ROOT)):sha(p) for p in [MAIN/'main_report_zh.md',MAIN/'experiment_summary_en.md',
            MAIN/'main_result_table.csv',MAIN/'final_metrics.csv',MAIN/'final_class_metrics.csv',*figdir.glob('*.png')]}})
