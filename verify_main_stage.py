"""Read saved PCA artifacts and independently verify stage-1 results; no model fits."""
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from src.common import ROOT, dump, sha
from src.main_protocol import MAIN, manifests, update_status

def main():
    summary = json.loads((MAIN / 'PCA_LogReg_stage_summary.json').read_text())
    assert summary['status'] == 'completed'
    for rel, expected in summary['artifact_sha256'].items():
        assert sha(ROOT / rel) == expected
    train, val = manifests()
    protocol = json.loads((MAIN / 'protocol_lock.json').read_text())
    test_path = MAIN / 'test_manifest.csv'
    assert sha(test_path) == protocol['manifest_sha256']['test']
    test = pd.read_csv(test_path)  # Metadata only.
    assert not set(train.lesion_group) & set(test.lesion_group)
    assert not set(val.lesion_group) & set(test.lesion_group)
    pred = pd.read_csv(MAIN / 'predictions/PCA_LogReg_seed0_validation_image.csv')
    assert pred.sample_id.tolist() == val.sample_id.tolist()
    assert pred.label.tolist() == val.label.tolist()
    assert not set(pred.sample_id) & set(test.sample_id)
    assert not list((MAIN / 'predictions').glob('*test*'))
    cols = [f'p{i}' for i in range(7)]
    independently_grouped = pred.groupby('lesion_group').agg({**{c: 'mean' for c in cols}, 'label': 'first'}).reset_index()
    metrics = pd.read_csv(MAIN / 'metrics.csv')
    class_metrics = pd.read_csv(MAIN / 'class_metrics.csv')
    errors = []
    for unit, f in [('image', pred), ('lesion', independently_grouped)]:
        probability, y = f[cols].values, f.label.values
        assert np.isfinite(probability).all() and np.allclose(probability.sum(1), 1, atol=1e-6)
        predicted = probability.argmax(1)
        p, r, fs, support = precision_recall_fscore_support(y, predicted, labels=range(7), zero_division=0)
        values = {'macro_f1': f1_score(y, predicted, labels=range(7), average='macro', zero_division=0),
                  'accuracy': accuracy_score(y, predicted), 'balanced_accuracy': float(r.mean()),
                  'macro_ovr_auc': roc_auc_score(y, probability, labels=range(7), multi_class='ovr', average='macro')}
        existing = metrics.loc[metrics.unit == unit].iloc[0]
        errors += [abs(values[k]-existing[k]) for k in values]
        classes = class_metrics[class_metrics.unit == unit].sort_values('label')
        assert np.allclose(classes[['precision', 'recall', 'f1', 'support']].values,
                           np.stack([p, r, fs, support], axis=1), atol=1e-12)
        cm = json.loads((MAIN / f'predictions/PCA_LogReg_seed0_validation_{unit}_confusion.json').read_text())
        assert np.array_equal(cm, confusion_matrix(y, predicted, labels=range(7)))
    assert max(errors) < 1e-12
    search = pd.read_csv(MAIN / 'pca_search.csv')
    assert len(search) == 9 and search.converged.all() and set(search.training_images) == {len(train)}
    chosen = search.sort_values(['validation_lesion_macro_f1', 'dimension', 'C'], ascending=[False, True, True]).iloc[0]
    assert int(chosen.dimension) == summary['selected_dimension'] and chosen.C == summary['selected_C']
    last = joblib.load(ROOT / summary['resume_checkpoint'])
    best = joblib.load(ROOT / summary['best_checkpoint'])
    assert len(last['candidates']) == 9 and last['identity'] == best['identity'] == summary['identity']
    assert best['pca'].n_samples_ == best['scaler'].n_samples_seen_ == len(train) == 8055
    assert best['training_sample_ids'] == train.sample_id.tolist()
    assert best['validation_sample_ids'] == val.sample_id.tolist()
    assert np.allclose(best['class_weights'], len(train)/(7*np.bincount(train.label, minlength=7)))
    # Verify completed-stage re-entry is an integrity check, not a refit.
    from src.main_pca import run
    unchanged = {rel: sha(ROOT / rel) for rel in summary['artifact_sha256']}
    run()
    assert all(sha(ROOT / rel) == expected for rel, expected in unchanged.items())
    pilot_hashes = json.loads((ROOT / 'outputs/pilot/artifact_hashes.json').read_text())
    assert all(sha(ROOT / rel) == digest for rel, digest in pilot_hashes.items())
    stage = json.loads((MAIN / 'stage_status.json').read_text())['stages']['PCA_LogReg']
    pid = int(stage['pid'])
    exited = False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        exited = True
    except PermissionError:
        pass
    assert exited, f'Training process {pid} has not been verified exited.'
    result = {'passed': True, 'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'metric_max_abs_error': float(max(errors)), 'class_metrics_and_confusion_match': True,
        'manifest_and_artifact_hashes_verified': True, 'fitted_rows': 8055, 'complete_candidates': 9,
        'tie_break_verified': True, 'completed_stage_reentry_did_not_refit_or_modify_outputs': True,
        'pilot_artifacts_unchanged': True, 'test_model_predictions': 0,
        'training_pid': pid, 'process_exit_verified': exited,
        'remaining_stages': 'awaiting_user_start', 'background_queue': False}
    dump(MAIN / 'stage1_checks.json', result)
    update_status('PCA_LogReg', 'completed', process_state='exited', process_exit_verified=True,
                  process_exit_check=str((MAIN / 'stage1_checks.json').relative_to(ROOT)))
    print(json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
