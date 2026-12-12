import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from .common import ROOT, dump, upsert_csv

LABELS = np.arange(7)
NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

def calculate(y, prob):
    y, prob = np.asarray(y), np.asarray(prob)
    assert prob.shape == (len(y), 7) and np.isfinite(prob).all()
    assert np.allclose(prob.sum(1), 1, atol=1e-5)
    pred = prob.argmax(1)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    auc = roc_auc_score(y, prob, labels=LABELS, average='macro', multi_class='ovr') if len(np.unique(y)) == 7 else np.nan
    return ({'macro_f1': f1_score(y, pred, labels=LABELS, average='macro', zero_division=0),
             'accuracy': accuracy_score(y, pred), 'balanced_accuracy': r.mean(), 'macro_ovr_auc': auc,
             'n': len(y)}, pd.DataFrame({'label': LABELS, 'class': NAMES, 'precision': p,
                                        'recall': r, 'f1': f, 'support': n}),
            confusion_matrix(y, pred, labels=LABELS))

def evaluate(name, manifest, prob):
    path = ROOT / 'outputs/pilot'
    frame = manifest.copy()
    for c in LABELS:
        frame[f'p{c}'] = prob[:, c]
    frame['prediction'] = prob.argmax(1)
    frame.to_csv(path / f'predictions/{name}_image.csv', index=False)
    units = [('image', frame)]
    if frame.lesion_group.notna().all():
        assert frame.groupby('lesion_group').label.nunique().max() == 1
        grouped = frame.groupby('lesion_group', sort=True).agg(
            {**{f'p{c}': 'mean' for c in LABELS}, 'label': 'first'}).reset_index()
        grouped.to_csv(path / f'predictions/{name}_lesion.csv', index=False)
        units.append(('lesion', grouped))
    metrics = []
    for unit, df in units:
        m, classes, cm = calculate(df.label.values, df[[f'p{c}' for c in LABELS]].values)
        m.update(model=name, unit=unit, status='completed', split='validation')
        classes['model'], classes['unit'] = name, unit
        upsert_csv(path / 'pilot_class_metrics.csv', classes, ['model', 'unit', 'label'])
        dump(path / f'predictions/{name}_{unit}_confusion.json', cm.tolist())
        metrics.append(m)
    upsert_csv(path / 'pilot_metrics.csv', pd.DataFrame(metrics), ['model', 'unit'])
    return metrics[-1]['macro_f1']

def selection_score(manifest, prob):
    if manifest.lesion_group.notna().all():
        temp = pd.DataFrame(prob)
        temp['group'], temp['label'] = manifest.lesion_group.values, manifest.label.values
        temp = temp.groupby('group').agg({**{c: 'mean' for c in LABELS}, 'label': 'first'})
        return calculate(temp.label.values, temp[list(LABELS)].values)[0]['macro_f1']
    return calculate(manifest.label.values, prob)[0]['macro_f1']
