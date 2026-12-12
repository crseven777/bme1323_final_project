"""Formal PCA baseline: complete cleaned training, validation selection, no test inference."""
from collections import Counter
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .common import ROOT, Monitor, dump, sha
from .data import load_images
from .main_protocol import MAIN, config, manifests, update_status
from .metrics import LABELS, NAMES, calculate, selection_score

CHECKPOINTS = ROOT / 'checkpoints/main'

def atomic_joblib(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    joblib.dump(data, temporary)
    os.replace(temporary, path)

def flatten(frame, arrays):
    x = np.empty((len(frame), 64*64*3), dtype=np.float32)
    for i, row in enumerate(frame.itertuples()):
        x[i] = np.asarray(Image.fromarray(arrays[row.official_split][row.original_index]).resize(
            (64, 64), Image.Resampling.BILINEAR), dtype=np.float32).ravel()/255
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    return x

def grouped(manifest, prob):
    f = manifest.copy()
    for c in LABELS:
        f[f'p{c}'] = prob[:, c]
    assert f.groupby('lesion_group').label.nunique().max() == 1
    return f.groupby('lesion_group', sort=True).agg(
        {**{f'p{c}': 'mean' for c in LABELS}, 'label': 'first'}).reset_index()

def identity():
    lock = json.loads((MAIN / 'protocol_lock.json').read_text())
    return {'protocol_sha256': sha(MAIN / 'protocol_lock.json'),
            'manifest_sha256': lock['manifest_sha256'], 'config_sha256': lock['config_sha256'],
            'source_sha256': {f'src/{name}': sha(ROOT / 'src' / name) for name in
                              ['main_pca.py', 'main_protocol.py', 'metrics.py', 'common.py']}}

def save_metrics(val, prob):
    (MAIN / 'predictions').mkdir(exist_ok=True)
    image = val.copy()
    for c in LABELS:
        image[f'p{c}'] = prob[:, c]
    image['prediction'] = prob.argmax(1)
    lesion = grouped(val, prob)
    lesion['prediction'] = lesion[[f'p{c}' for c in LABELS]].values.argmax(1)
    all_metrics, all_classes = [], []
    for unit, f in [('image', image), ('lesion', lesion)]:
        f.to_csv(MAIN / f'predictions/PCA_LogReg_seed0_validation_{unit}.csv', index=False)
        m, classes, cm = calculate(f.label.values, f[[f'p{c}' for c in LABELS]].values)
        m.update(model='PCA_LogReg', seed=0, unit=unit, split='validation', stage='main', status='completed')
        classes['model'], classes['seed'], classes['unit'], classes['split'] = 'PCA_LogReg', 0, unit, 'validation'
        all_metrics.append(m)
        all_classes.append(classes)
        dump(MAIN / f'predictions/PCA_LogReg_seed0_validation_{unit}_confusion.json', cm.tolist())
    pd.DataFrame(all_metrics).to_csv(MAIN / 'metrics.csv', index=False)
    pd.concat(all_classes, ignore_index=True).to_csv(MAIN / 'class_metrics.csv', index=False)
    return all_metrics

def numerics(saved, x, xv, prob):
    pca, d, scaler, model = [saved[k] for k in ['pca', 'dimension', 'scaler', 'classifier']]
    # Non-BLAS float64 projection/linear predictor for every validation image.
    projection = np.einsum('ij,kj->ik', xv.astype(np.float64)-pca.mean_.astype(np.float64),
                           pca.components_[:d].astype(np.float64), optimize=False)
    projected_blas = pca.transform(xv)[:, :d]
    standardized = (projection-scaler.mean_)/scaler.scale_
    logits = np.einsum('ij,kj->ik', standardized, model.coef_, optimize=False)+model.intercept_
    independent = softmax(logits, axis=1)
    projection_error = float(np.max(np.abs(projection-projected_blas)))
    probability_error = float(np.max(np.abs(independent-prob)))
    identical = bool(np.array_equal(independent.argmax(1), prob.argmax(1)))
    orthogonality = float(np.max(np.abs(np.einsum('ij,kj->ik', pca.components_.astype(np.float64),
        pca.components_.astype(np.float64), optimize=False)-np.eye(len(pca.components_)))))
    # Independent fitted-moment checks supplement inference, without claiming an
    # independent implementation of the complete randomized SVD fitting process.
    train8 = np.einsum('ij,kj->ik', x.astype(np.float64)-pca.mean_.astype(np.float64),
                       pca.components_[:8].astype(np.float64), optimize=False)
    variance = np.var(train8, axis=0, ddof=1)
    variance_relative_error = float(np.max(np.abs(variance-pca.explained_variance_[:8])/pca.explained_variance_[:8]))
    parameters_finite = all(np.isfinite(a).all() for a in [pca.components_, pca.mean_,
                            pca.explained_variance_, scaler.mean_, scaler.scale_, model.coef_, model.intercept_])
    checks = {'all_parameters_finite': bool(parameters_finite),
        'pca_fitted_rows': int(pca.n_samples_), 'scaler_fitted_rows': int(scaler.n_samples_seen_),
        'train_mean_exact_match': bool(np.array_equal(pca.mean_, x.mean(axis=0))),
        'orthogonality_max_abs_error': orthogonality,
        'first8_train_projection_variance_max_relative_error': variance_relative_error,
        'nonBLAS_float64_all_val_projection_max_abs_error': projection_error,
        'nonBLAS_float64_all_val_probability_max_abs_error': probability_error,
        'all_validation_argmax_identical': identical,
        'fixed_tolerances': {'orthogonality': 1e-4, 'first8_variance_relative': 1e-3,
                             'projection_absolute': 5e-4, 'probability_absolute': 1e-4},
        'limitation': 'Fitted moments and full validation inference independently checked; not an independent non-BLAS refit of randomized SVD.'}
    dump(MAIN / 'PCA_LogReg_numerical_checks.json', checks)
    assert parameters_finite and checks['train_mean_exact_match']
    assert pca.n_samples_ == scaler.n_samples_seen_ == len(x)
    assert orthogonality < 1e-4 and variance_relative_error < 1e-3
    assert projection_error < 5e-4 and probability_error < 1e-4 and identical
    return checks

def run():
    stage_start = time.perf_counter()
    cfg = config()['pca']
    train, val = manifests()
    key = identity()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    best_path, last_path = [CHECKPOINTS / f'PCA_LogReg_{s}.joblib' for s in ['best', 'last']]
    shared_path = CHECKPOINTS / 'PCA_LogReg_shared.joblib'
    summary_path = MAIN / 'PCA_LogReg_stage_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary['status'] == 'completed':
            assert summary['identity'] == key
            for rel, digest in summary['artifact_sha256'].items():
                assert sha(ROOT / rel) == digest, f'Completed artifact changed: {rel}'
            print('PCA_LogReg already completed and hashes verified; no refit.', flush=True)
            return summary
    update_status('PCA_LogReg', 'running', pid=os.getpid(), process_exit_verified=False,
                  started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    phase_times, records, resumed_count = {}, [], 0
    training_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, Monitor() as monitor, threadpool_limits(limits=cfg['cpu_threads']):
        warnings.simplefilter('always', RuntimeWarning)
        warnings.simplefilter('always', ConvergenceWarning)
        arrays = load_images()
        tic = time.perf_counter()
        x, xv = flatten(train, arrays), flatten(val, arrays)
        phase_times['preprocess_train_and_val_s'] = time.perf_counter()-tic
        tic = time.perf_counter()
        if last_path.exists():
            last = joblib.load(last_path)
            assert last['identity'] == key
            pca, records = last['pca'], last['candidates']
            resumed_count = len(records)
        elif shared_path.exists():
            shared = joblib.load(shared_path)
            assert shared['identity'] == key
            pca = shared['pca']
        else:
            pca = PCA(n_components=max(cfg['dimensions']), svd_solver='randomized', random_state=cfg['seed'])
            pca.fit(x)
            atomic_joblib({'pca': pca, 'identity': key}, shared_path)
        assert pca.n_samples_ == len(train) and np.isfinite(pca.components_).all()
        phase_times['shared_pca_fit_or_restore_and_save_s'] = time.perf_counter()-tic
        tic = time.perf_counter()
        z, zv = pca.transform(x), pca.transform(xv)
        assert np.isfinite(z).all() and np.isfinite(zv).all()
        phase_times['train_val_pca_transform_s'] = time.perf_counter()-tic
        w = len(train)/(7*np.bincount(train.label, minlength=7))
        done = {(r['dimension'], r['C']) for r in records}
        tic = time.perf_counter()
        for d in sorted(cfg['dimensions']):
            scaler = StandardScaler().fit(z[:, :d])
            a, b = scaler.transform(z[:, :d]), scaler.transform(zv[:, :d])
            for c in sorted(cfg['C']):
                if (d, c) in done:
                    continue
                fit_start = time.perf_counter()
                clf = LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=cfg['max_iter'],
                    tol=cfg['tol'], class_weight=dict(enumerate(w)), random_state=cfg['seed'])
                clf.fit(a, train.label.values)
                prob = clf.predict_proba(b)
                assert np.array_equal(clf.classes_, LABELS) and clf.coef_.shape == (7, d)
                assert np.isfinite(clf.coef_).all() and int(clf.n_iter_.max()) < cfg['max_iter']
                score = selection_score(val, prob)
                row = {'dimension': d, 'C': c, 'validation_lesion_macro_f1': score,
                       'validation_image_macro_f1': calculate(val.label, prob)[0]['macro_f1'],
                       'fit_and_validate_s': time.perf_counter()-fit_start,
                       'n_iter': int(clf.n_iter_.max()), 'converged': True,
                       'training_images': len(train), 'seed': cfg['seed']}
                records.append({**row, 'classifier': clf, 'scaler': scaler, 'probability': prob})
                atomic_joblib({'identity': key, 'pca': pca, 'candidates': records,
                              'resume_scope': 'completed candidates; interrupted LBFGS candidate restarts'}, last_path)
                rows = [{k: v for k, v in r.items() if k not in ['classifier', 'scaler', 'probability']} for r in records]
                pd.DataFrame(rows).to_csv(MAIN / 'pca_search.csv', index=False)
                print('PCA candidate:', row, flush=True)
        phase_times['grid_fit_validation_and_resume_checkpoint_s'] = time.perf_counter()-tic
        assert len(records) == len(cfg['dimensions'])*len(cfg['C']) == 9
        best = sorted(records, key=lambda r: (-r['validation_lesion_macro_f1'], r['dimension'], r['C']))[0]
        selected = {'pca': pca, 'dimension': best['dimension'], 'C': best['C'], 'scaler': best['scaler'],
                    'classifier': best['classifier'], 'identity': key, 'config': config(),
                    'class_weights': w, 'training_sample_ids': train.sample_id.tolist(),
                    'validation_sample_ids': val.sample_id.tolist(), 'training_rows': len(train)}
        atomic_joblib(selected, best_path)
        training_wall = time.perf_counter()-training_start
        verify_start = time.perf_counter()
        restored = joblib.load(best_path)
        prob = restored['classifier'].predict_proba(restored['scaler'].transform(restored['pca'].transform(xv)[:, :best['dimension']]))
        assert np.allclose(prob, best['probability'], atol=1e-6)
        assert np.array_equal(prob.argmax(1), best['probability'].argmax(1))
        assert selection_score(val, prob) == best['validation_lesion_macro_f1']
        checks = numerics(restored, x, xv, prob)
        metrics = save_metrics(val, prob)
        verify_wall = time.perf_counter()-verify_start
    pd.DataFrame(monitor.rows).to_csv(MAIN / 'PCA_LogReg_memory_samples.csv', index=False)
    warning_counts = Counter((str(w.category.__name__), str(w.message)) for w in caught)
    dump(MAIN / 'PCA_LogReg_warnings.json', {'warnings': [
        {'category': category, 'message': message, 'count': n} for (category, message), n in warning_counts.items()],
        'convergence_warning_count': sum(n for (c, _), n in warning_counts.items() if c == 'ConvergenceWarning'),
        'handling': 'Warnings retained, finite checks enforced; independent float64 non-BLAS checks saved separately.'})
    assert not any(c == 'ConvergenceWarning' for c, _ in warning_counts)
    runtime = {'model': 'PCA_LogReg', 'seed': 0, 'stage': 'main', 'device': 'cpu',
        'train_images': len(train), 'train_groups': train.lesion_group.nunique(),
        'training_selection_wall_s': training_wall, 'checkpoint_load_and_checks_s': verify_wall,
        'stage_wall_s': time.perf_counter()-stage_start,
        'timing_scope': 'training_selection includes RGB preprocessing, one shared PCA, 9 scaler/classifier candidate evaluations, checkpoint writes; preflight, restored-model checks, figures/report excluded',
        'resumed_candidates': resumed_count, 'microbatch': None, 'gradient_accumulation': None,
        'mps_current_allocated_peak_bytes': None, 'mps_driver_allocated_peak_bytes': None,
        'classifier_fitted_numeric_parameters': best['classifier'].coef_.size+best['classifier'].intercept_.size,
        'pipeline_stored_numeric_parameters': pca.components_.size+pca.mean_.size+best['scaler'].mean_.size*2+
                                              best['classifier'].coef_.size+best['classifier'].intercept_.size,
        **monitor.summary(), **phase_times}
    pd.DataFrame([runtime]).to_csv(MAIN / 'runtime_summary.csv', index=False)
    history = pd.read_csv(MAIN / 'pca_search.csv').copy()
    history['event'] = 'candidate_completed'
    history['model'], history['stage'] = 'PCA_LogReg', 'main'
    history.to_csv(MAIN / 'training_history.csv', index=False)
    summary = {'status': 'completed', 'model': 'PCA_LogReg', 'seed': 0, 'identity': key,
        'selected_dimension': best['dimension'], 'selected_C': best['C'], 'selected_on': 'validation lesion Macro-F1',
        'epochs': None, 'best_epoch': None, 'completed_candidates': 9, 'metrics': metrics,
        'runtime': runtime, 'numerical_checks': checks,
        'best_checkpoint': str(best_path.relative_to(ROOT)), 'resume_checkpoint': str(last_path.relative_to(ROOT)),
        'test_inference_performed': False, 'next_stage': 'ResNet18', 'next_stage_status': 'awaiting_user_start',
        'artifact_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [best_path, last_path, shared_path,
            MAIN / 'pca_search.csv', MAIN / 'metrics.csv', MAIN / 'class_metrics.csv', MAIN / 'training_history.csv',
            MAIN / 'runtime_summary.csv', MAIN / 'PCA_LogReg_numerical_checks.json',
            MAIN / 'predictions/PCA_LogReg_seed0_validation_image.csv',
            MAIN / 'predictions/PCA_LogReg_seed0_validation_lesion.csv']}}
    dump(summary_path, summary)
    update_status('PCA_LogReg', 'completed', result_file=str(summary_path.relative_to(ROOT)),
                  completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), process_state='returning',
                  next_stage='ResNet18', next_stage_status='awaiting_user_start')
    print('PCA stage complete:', best['dimension'], best['C'], metrics[-1], flush=True)
    return summary
