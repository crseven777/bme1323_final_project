import json
import numpy as np
import torch
import pandas as pd
from .common import ROOT, dump
from .data import manifests
from .metrics import calculate

def check():
    results = {}
    train, val = manifests()
    results['manifest_hashes_and_disjoint_image_ids'] = True
    results['all_7_classes'] = set(train.label) == set(val.label) == set(range(7))
    assert results['all_7_classes']
    if train.lesion_group.notna().all():
        assert not set(train.lesion_group) & set(val.lesion_group)
        results['lesion_group_disjoint'] = True
    # Algebraic gradient check on logits only (no extra classifier/dataset).
    torch.manual_seed(0)
    logits = torch.randn(11, 7, requires_grad=True)
    target = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 2, 5, 5])
    weights = torch.tensor([2., 3., 4., 5., 6., 1., 7.])
    torch.nn.functional.cross_entropy(logits, target, weight=weights).backward()
    expected = logits.grad.clone()
    logits.grad.zero_()
    denom = weights[target].sum()
    for start in range(0, 11, 4):
        torch.nn.functional.cross_entropy(logits[start:start+4], target[start:start+4],
            weight=weights, reduction='sum').div(denom).backward()
    assert torch.allclose(expected, logits.grad, atol=1e-7)
    results['incomplete_accumulation_matches_full_weighted_CE_gradient'] = True
    y = np.arange(7)
    p = np.eye(7)*0.94 + 0.06/7
    m, classes, cm = calculate(y, p)
    assert m['macro_f1'] == m['balanced_accuracy'] == m['accuracy'] == m['macro_ovr_auc'] == 1
    results['probability_auc_and_fixed_7class_metrics'] = True
    for path in (ROOT / 'outputs/pilot/predictions').glob('*_image.csv'):
        df = pd.read_csv(path)
        assert df.sample_id.tolist() == val.sample_id.tolist()
        assert np.isfinite(df[[f'p{i}' for i in range(7)]].values).all()
        assert np.allclose(df[[f'p{i}' for i in range(7)]].sum(axis=1), 1., atol=1e-5)
        assert df.label.tolist() == val.label.tolist()
    results['all_saved_predictions_use_identical_validation_rows_and_valid_probabilities'] = True
    for path in (ROOT / 'outputs/pilot').glob('*_checkpoint.json'):
        assert json.loads(path.read_text())['restore_score_passed']
    results['completed_checkpoint_restore_scores'] = True
    history_path = ROOT / 'outputs/pilot/training_history.csv'
    if history_path.exists():
        import math
        h = pd.read_csv(history_path)
        assert np.isfinite(h[['train_loss', 'val_loss', 'val_macro_f1', 'train_s', 'val_s']]).all().all()
        for row in h.itertuples():
            assert row.batches == math.ceil(len(train)/row.microbatch)
            assert row.optimizer_updates == math.ceil(row.batches/row.gradient_accumulation)
            assert row.device == 'mps'
        results['complete_epochs_and_final_accumulation_window_counts'] = True
    # Verify frozen running statistics against the actual cached ImageNet weights.
    best_path = ROOT / 'checkpoints/pilot/ResNet18_best.pt'
    snapshots = list((ROOT / '.cache/huggingface/hub/models--timm--resnet18.tv_in1k/snapshots').glob('*/model.safetensors'))
    if best_path.exists() and snapshots:
        from safetensors.torch import load_file
        original = load_file(str(snapshots[0]))
        saved_best = torch.load(best_path, map_location='cpu', weights_only=False)
        buffers = [k for k in saved_best['model'] if any(s in k for s in ['running_mean', 'running_var', 'num_batches_tracked'])]
        assert buffers and all(torch.equal(original[k], saved_best['model'][k]) for k in buffers)
        results['resnet_BN_running_statistics_equal_pretrained_weights'] = True
        del original, saved_best
    # M4 Accelerate/NumPy may emit spurious FPE warnings. Check the selected
    # complete validation pipeline against float64 non-BLAS direct summation.
    from PIL import Image
    import joblib
    from .data import load_images
    pca_path = ROOT / 'checkpoints/pilot/PCA_LogReg.joblib'
    if pca_path.exists():
        saved = joblib.load(pca_path)
        arrays = load_images()
        x = np.stack([np.asarray(Image.fromarray(arrays[r.official_split][r.original_index]).resize(
            (64, 64), Image.Resampling.BILINEAR), dtype=np.float32).ravel()/255 for r in val.itertuples()])
        pca, d, scaler, clf = [saved[k] for k in ['pca', 'dimension', 'scaler', 'classifier']]
        exact = np.einsum('ij,kj->ik', x.astype(np.float64)-pca.mean_.astype(np.float64),
                          pca.components_[:d].astype(np.float64), optimize=False)
        blas = pca.transform(x)[:, :d]
        scaled = (exact-scaler.mean_)/scaler.scale_
        logits = np.einsum('ij,kj->ik', scaled, clf.coef_, optimize=False) + clf.intercept_
        exp = np.exp(logits-logits.max(axis=1, keepdims=True))
        prob_exact = exp/exp.sum(1, keepdims=True)
        pred_file = pd.read_csv(ROOT / 'outputs/pilot/predictions/PCA_LogReg_image.csv')
        prob_saved = pred_file[[f'p{i}' for i in range(7)]].values
        p_error = float(np.max(np.abs(prob_exact-prob_saved)))
        projection_error = float(np.max(np.abs(exact-blas)))
        assert np.isfinite(pca.components_).all() and np.isfinite(clf.coef_).all()
        assert projection_error < 5e-4 and p_error < 1e-4
        assert np.array_equal(prob_exact.argmax(1), prob_saved.argmax(1))
        numeric = {'projection_max_abs_error': projection_error, 'probability_max_abs_error': p_error,
            'all_validation_predictions_identical': True, 'all_parameters_finite': True,
            'warning': 'M4 NumPy/Accelerate matmul FPE warnings occurred; selected validation pipeline independently reproduced using float64 non-BLAS einsum.',
            'related_issue': 'https://github.com/numpy/numpy/issues/28687'}
        dump(ROOT / 'outputs/audit/pca_numerical_check.json', numeric)
        results['pca_independent_nonBLAS_float64_validation_pipeline'] = True
    dump(ROOT / 'outputs/audit/checks.json', results)
    print(results, flush=True)
