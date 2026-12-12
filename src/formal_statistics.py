"""Paired, class-stratified lesion bootstrap of seed-mean Macro-F1 differences."""
import numpy as np
import pandas as pd
from .common import ROOT,sha
from .formal_runtime import MAIN,MODELS,atomic_json,configuration,read,verify_analysis_identity

def macro_f1_fixed(y,pred):
    cm = np.bincount(np.asarray(y,dtype=int)*7+np.asarray(pred,dtype=int),minlength=49).reshape(7,7)
    denom = cm.sum(1)+cm.sum(0)
    return float(np.divide(2*np.diag(cm),denom,out=np.zeros(7,dtype=float),where=denom != 0).mean())

def paired_bootstrap(y,predictions,repeats=2000,seed=0):
    """predictions maps (model,budget,seed) to aligned lesion hard predictions.

    Predictions have already been derived from within-lesion mean probabilities.
    Each replicate reuses the same sampled lesions across ALL models and seeds.
    """
    y = np.asarray(y)
    by_class = [np.flatnonzero(y == c) for c in range(7)]
    if any(len(ix) == 0 for ix in by_class):
        raise ValueError('All seven classes must be present for the fixed stratified bootstrap.')
    if any(len(p) != len(y) for p in predictions.values()):
        raise ValueError('Unaligned prediction arrays.')
    rng = np.random.default_rng(seed)
    main = {'PCA_LogReg':[('PCA_LogReg','full',0)],
            **{m:[(m,'full',s) for s in [0,1,2]] for m in MODELS}}
    def estimates(indices):
        f1 = {key:macro_f1_fixed(y[indices],np.asarray(pred)[indices]) for key,pred in predictions.items()}
        avg = {m:float(np.mean([f1[k] for k in keys])) for m,keys in main.items()}
        delta100 = f1[('DeiT-Tiny','full',0)]-f1[('ResNet18','full',0)]
        delta50 = f1[('DeiT-Tiny','half',0)]-f1[('ResNet18','half',0)]
        values = {f'main_{m}_MacroF1':value for m,value in avg.items()}
        for a,b in [('DeiT-Tiny','ResNet18'),('Swin-T','ResNet18'),('Swin-T','DeiT-Tiny'),
                    ('ResNet18','PCA_LogReg'),('DeiT-Tiny','PCA_LogReg'),('Swin-T','PCA_LogReg')]:
            values[f'main_{a}_minus_{b}'] = avg[a]-avg[b]
        values.update(robustness_delta100_seed0=delta100,robustness_delta50_seed0=delta50,
                      robustness_change_delta50_minus_delta100_seed0=delta50-delta100)
        return values
    point = estimates(np.arange(len(y)))
    draws = {k:np.empty(repeats) for k in point}
    for i in range(repeats):
        indices = np.concatenate([rng.choice(ix,len(ix),replace=True) for ix in by_class])
        for key,value in estimates(indices).items():
            draws[key][i] = value
    summary = [{'comparison':k,'estimate':point[k],'ci_lower':float(np.quantile(v,.025)),
                'ci_upper':float(np.quantile(v,.975)),'repeats':repeats,
                'role':'primary' if k == 'main_DeiT-Tiny_minus_ResNet18' else 'descriptive'}
               for k,v in draws.items()]
    return pd.DataFrame(summary),draws

def analyze_saved_test():
    lock = read(MAIN/'test_checkpoint_lock.json')
    verify_analysis_identity(lock)
    entries = [('PCA_LogReg','full',0)]+[(r['model'],r['budget'],r['seed']) for r in lock['runs']]
    prediction,reference = {},None
    metric_frames,class_frames = [],[]
    for model,budget,seed in entries:
        out = MAIN/f'test/{model}_{budget}_seed{seed}'
        complete = read(out/'complete.json')
        if complete['test_lock_sha256'] != sha(MAIN/'test_checkpoint_lock.json'):
            raise RuntimeError('Test prediction identity mismatch.')
        for rel,digest in complete['artifacts'].items():
            if sha(ROOT/rel) != digest:
                raise RuntimeError('Test output digest changed.')
        df = pd.read_csv(out/'test_lesion.csv').sort_values('lesion_group').reset_index(drop=True)
        if reference is None:
            reference = df[['lesion_group','label']]
        elif not reference.equals(df[['lesion_group','label']]):
            raise RuntimeError('Cannot pair different test lesions or labels.')
        probability = df[[f'p{i}' for i in range(7)]].values
        if not np.isfinite(probability).all() or not np.allclose(probability.sum(1),1,atol=1e-5):
            raise RuntimeError('Invalid test probabilities.')
        prediction[(model,budget,seed)] = probability.argmax(1)
        metric_frames.append(pd.read_csv(out/'test_metrics.csv'))
        class_frames.append(pd.read_csv(out/'test_class_metrics.csv'))
    metrics = pd.concat(metric_frames,ignore_index=True)
    metrics.to_csv(MAIN/'final_metrics.csv',index=False)
    pd.concat(class_frames,ignore_index=True).to_csv(MAIN/'final_class_metrics.csv',index=False)
    rows = []
    for (model,budget,unit),g in metrics.groupby(['model','budget','unit']):
        row = {'model':model,'budget':budget,'unit':unit,'seeds':len(g),'n':int(g.n.iloc[0])}
        for key in ['macro_f1','accuracy','balanced_accuracy','macro_ovr_auc']:
            row[key+'_mean'] = g[key].mean()
            row[key+'_sd'] = g[key].std(ddof=1) if len(g) > 1 else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(MAIN/'final_metrics_summary.csv',index=False)
    cfg = configuration()['bootstrap']
    summary,draws = paired_bootstrap(reference.label.values,prediction,cfg['repeats'],cfg['seed'])
    folder = MAIN/'bootstrap'
    folder.mkdir(exist_ok=True)
    summary.to_csv(folder/'paired_macro_f1_summary.csv',index=False)
    np.savez_compressed(folder/'paired_macro_f1_draws.npz',**draws)
    atomic_json(folder/'analysis_lock.json',{'test_lock_sha256':sha(MAIN/'test_checkpoint_lock.json'),
        'repeats':cfg['repeats'],'seed':cfg['seed'],'unit':'corrected lesion group',
        'resampling':'Within true class, with replacement; identical lesion samples across all models and seeds',
        'primary_effect':'Mean of three corresponding DeiT-Tiny minus ResNet18 seed differences',
        'interval':'2.5% and 97.5% percentiles; conditional on trained models; seed variability reported separately',
        'image_level_CI':'not computed; image-level point metrics auxiliary',
        'robustness':'50% and 100% comparisons use seed=0 only; same resampled test lesions'})
    return summary
