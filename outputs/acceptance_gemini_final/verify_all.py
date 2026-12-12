#!/usr/bin/env python3
"""Independent read-only final acceptance audit for BME1323 DermaMNIST benchmark.

Does NOT modify any existing project files, does NOT retrain or refit models,
and does NOT import project metric/statistics functions for recomputation.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch
import yaml

ROOT = Path('/home/wll/bme1323/dermamnist_benchmark')
MAIN = ROOT / 'outputs/main'
OUT_DIR = ROOT / 'outputs/acceptance_gemini_final'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text())


# =============================================================================
# Section A: Data Provenance & Leakage
# =============================================================================
def audit_section_a():
    res = {'passed': True, 'checks': {}, 'issues': []}
    lock = load_json(MAIN / 'protocol_lock.json')
    audit = load_json(ROOT / 'outputs/audit/data_audit_report.json')

    # 1. Official 224 NPZ & native resolution check (not upscaled 28x28)
    npz_path = ROOT / 'data/dermamnist_224.npz'
    npz_sha = sha256_file(npz_path)
    npz_md5 = md5_file(npz_path)
    from medmnist import INFO
    official_md5_224 = INFO['dermamnist']['MD5_224']
    res['checks']['npz_sha256_matches_lock'] = (npz_sha == lock['source_npz_sha256'] == audit['sha256'])
    res['checks']['npz_md5_matches_medmnist_official_224'] = (npz_md5 == official_md5_224 == audit['md5'])

    # Verify native 224x224 high-frequency content vs upscaled 28x28 reference
    ref28_path = ROOT / 'data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/NPZ_files/dermamnist_original.npz'
    with np.load(npz_path) as z224, np.load(ref28_path) as z28:
        arr224 = {s: z224[f'{s}_images'] for s in ['train', 'val', 'test']}
        shapes_224 = {s: list(arr224[s].shape) for s in ['train', 'val', 'test']}
        dtypes_224 = {s: str(arr224[s].dtype) for s in ['train', 'val', 'test']}
        train224 = arr224['train']
        train28 = z28['train_images']
        # Sample 50 images from train: compare 224 native vs 28->224 bilinear upscaled
        diffs_vs_upscaled = []
        for idx in range(50):
            im224 = train224[idx].astype(np.float32)
            im28_up = np.asarray(
                Image.fromarray(train28[idx]).resize((224, 224), Image.Resampling.BILINEAR),
                dtype=np.float32
            )
            diffs_vs_upscaled.append(float(np.sqrt(np.mean((im224 - im28_up) ** 2))))
        del arr224, train224, train28
    res['checks']['npz_shapes'] = shapes_224
    res['checks']['npz_dtypes'] = dtypes_224
    res['checks']['native_224_vs_upscaled28_rmse_min'] = min(diffs_vs_upscaled)
    res['checks']['native_224_vs_upscaled28_rmse_mean'] = float(np.mean(diffs_vs_upscaled))
    res['checks']['confirmed_not_upscaled_28'] = min(diffs_vs_upscaled) > 1.0

    # 2. Verify data_ready.json & npy caches
    data_ready = load_json(ROOT / 'outputs/platform/ubuntu/data_ready.json')
    npy_checks = {}
    for rel, expected_sha in data_ready['array_sha256'].items():
        p = ROOT / rel
        arr = np.load(p, mmap_mode='r')
        npy_checks[rel] = {
            'sha256_match': sha256_file(p) == expected_sha,
            'shape': list(arr.shape),
            'dtype': str(arr.dtype),
        }
    res['checks']['npy_caches'] = npy_checks

    # 3. Verify metadata hashes & replay mapping + Union-Find + split priority
    meta_hashes_ok = all(sha256_file(ROOT / rel) == h for rel, h in lock['metadata_sha256'].items())
    res['checks']['metadata_sha256_match'] = meta_hashes_ok

    sm = pd.read_csv(ROOT / 'outputs/audit/split_manifest.csv')
    split_info = pd.read_csv(ROOT / 'data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/dermamnist_split_info.csv')
    ham = pd.read_csv(ROOT / 'data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/DermaMNIST_Analysis/HAM10000_metadata.csv')
    dups = pd.read_csv(ROOT / 'data/metadata/Corrected-Skin-Image-Datasets/DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv')
    xres = pd.read_csv(ROOT / 'outputs/audit/cross_resolution_index_verification.csv')

    dx_map = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
    j1 = sm.merge(split_info.rename(columns={'split': 'official_split', 'index': 'original_index'}),
                  on=['official_split', 'original_index'], validate='one_to_one', suffixes=('', '_ref'))
    j2 = sm.merge(ham[['image_id', 'lesion_id', 'dx']], on='image_id', validate='one_to_one', suffixes=('', '_ref'))

    # Independent Union-Find replay
    parent = {img: img for img in sm['image_id']}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    for _, g in sm.groupby('lesion_id'):
        imgs = g['image_id'].tolist()
        for im in imgs[1:]:
            union(imgs[0], im)
    for row in dups.itertuples():
        union(row.from_img.split('.')[0], row.to_img.split('.')[0])
    for _, g in sm.groupby('pixel_sha256'):
        imgs = g['image_id'].tolist()
        for im in imgs[1:]:
            union(imgs[0], im)

    replayed_group = sm['image_id'].map(find)
    # Check partition equivalence (group IDs may differ by representative choice, so check bijective mapping)
    g_map = sm.assign(rep=replayed_group).groupby('lesion_group')['rep'].nunique().max()
    g_map_inv = sm.assign(rep=replayed_group).groupby('rep')['lesion_group'].nunique().max()
    split_order = {'train': 0, 'val': 1, 'test': 2}
    replayed_clean_split = sm.groupby('lesion_group')['official_split'].transform(
        lambda s: min(s, key=lambda x: split_order[x])
    )

    res['checks']['split_manifest_rows'] = int(len(sm))
    res['checks']['split_info_exact_match'] = bool((j1['image_id'] == j1['image_id_ref']).all() and len(j1) == 10015)
    res['checks']['ham_lesion_and_dx_match'] = bool(
        (j2['lesion_id'] == j2['lesion_id_ref']).all() and (j2['dx_ref'].map(dx_map) == j2['label']).all()
    )
    res['checks']['cross_res_verification'] = {
        'rows': int(len(xres)),
        'all_nearest_same_group': bool(xres['nearest_same_group'].all()),
        'exact_index_nearest': int(xres['exact_index_nearest'].sum()) if 'exact_index_nearest' in xres else None,
        'max_own_rmse': float(xres['own_index_rmse_0_255'].max()),
    }
    res['checks']['union_find_partition_exact_bijection'] = bool(g_map == 1 and g_map_inv == 1)
    res['checks']['within_group_label_conflicts'] = int((sm.groupby('lesion_group')['label'].nunique() > 1).sum())
    res['checks']['clean_split_priority_replayed_exact'] = bool((replayed_clean_split == sm['clean_split']).all())

    # 4. Locked main manifests & disjointness
    manifests = {}
    manifest_hashes_ok = True
    for s in ['train', 'val', 'test']:
        p = MAIN / f'{s}_manifest.csv'
        h_ok = (sha256_file(p) == lock['manifest_sha256'][s])
        manifest_hashes_ok = manifest_hashes_ok and h_ok
        manifests[s] = pd.read_csv(p)
    overlaps_sample = {
        f'{a}-{b}': len(set(manifests[a]['sample_id']) & set(manifests[b]['sample_id']))
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]
    }
    overlaps_group = {
        f'{a}-{b}': len(set(manifests[a]['lesion_group']) & set(manifests[b]['lesion_group']))
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]
    }
    res['checks']['main_manifest_hashes_match_lock'] = manifest_hashes_ok
    res['checks']['main_manifest_counts'] = {
        s: {'images': int(len(df)), 'lesion_groups': int(df['lesion_group'].nunique()),
            'classes_present': int(df['label'].nunique())}
        for s, df in manifests.items()
    }
    res['checks']['main_sample_id_overlaps'] = overlaps_sample
    res['checks']['main_lesion_group_overlaps'] = overlaps_group

    # 5. 50% robustness subset replay
    sub_path = ROOT / 'outputs/robustness/train_50pct_manifest.csv'
    sub_lock = load_json(ROOT / 'outputs/robustness/sampling_lock.json')
    sub_df = pd.read_csv(sub_path)
    full_train = manifests['train']
    rng = np.random.default_rng(0)
    picked = []
    for c in range(7):
        groups = sorted(full_train.loc[full_train['label'] == c, 'lesion_group'].unique())
        picked.extend(rng.choice(groups, max(1, round(len(groups) * 0.5)), replace=False))
    replayed_sub = full_train[full_train['lesion_group'].isin(picked)].reset_index(drop=True)
    # Check all images of selected lesion groups are retained
    all_group_images_retained = (
        len(sub_df) == len(full_train[full_train['lesion_group'].isin(sub_df['lesion_group'].unique())])
    )
    res['checks']['subset_50pct'] = {
        'sha256_matches_lock': sha256_file(sub_path) == sub_lock['manifest_sha256'],
        'protocol_sha_matches': sub_lock['protocol_sha256'] == sha256_file(MAIN / 'protocol_lock.json'),
        'replayed_exact_match': bool(sub_df.equals(replayed_sub)),
        'all_group_images_retained': bool(all_group_images_retained),
        'images': int(len(sub_df)),
        'groups': int(sub_df['lesion_group'].nunique()),
        'classes_present': int(sub_df['label'].nunique()),
        'subset_val_overlap': len(set(sub_df['lesion_group']) & set(manifests['val']['lesion_group'])),
        'subset_test_overlap': len(set(sub_df['lesion_group']) & set(manifests['test']['lesion_group'])),
    }

    # Check overall Section A pass
    critical = [
        res['checks']['npz_sha256_matches_lock'],
        res['checks']['npz_md5_matches_medmnist_official_224'],
        res['checks']['confirmed_not_upscaled_28'],
        res['checks']['metadata_sha256_match'],
        res['checks']['split_info_exact_match'],
        res['checks']['ham_lesion_and_dx_match'],
        res['checks']['union_find_partition_exact_bijection'],
        res['checks']['within_group_label_conflicts'] == 0,
        res['checks']['clean_split_priority_replayed_exact'],
        res['checks']['main_manifest_hashes_match_lock'],
        all(v == 0 for v in overlaps_sample.values()),
        all(v == 0 for v in overlaps_group.values()),
        res['checks']['subset_50pct']['replayed_exact_match'],
        res['checks']['subset_50pct']['all_group_images_retained'],
    ]
    res['passed'] = all(critical)
    return res


# =============================================================================
# Independent metric function (zero imports from src/metrics.py or formal_statistics.py)
# =============================================================================
def indep_metrics(y_true: np.ndarray, probs: np.ndarray):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    assert probs.ndim == 2 and probs.shape == (len(y_true), 7)
    assert np.isfinite(probs).all()
    assert (probs >= -1e-7).all() and (probs <= 1.0 + 1e-7).all()
    row_sums = probs.sum(axis=1)
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    assert max_sum_err <= 1e-5, f'Row sum error {max_sum_err}'

    pred = np.argmax(probs, axis=1)
    cm = np.zeros((7, 7), dtype=int)
    for yt, yp in zip(y_true, pred):
        cm[yt, yp] += 1

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    support = cm.sum(axis=1).astype(int)

    precision = np.divide(tp, tp + fp, out=np.zeros(7), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(7), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(7), where=(2 * tp + fp + fn) > 0)

    macro_f1 = float(f1.mean())
    accuracy = float(tp.sum() / len(y_true))
    balanced_accuracy = float(recall.mean())
    macro_ovr_auc = float(roc_auc_score(y_true, probs, labels=list(range(7)), average='macro', multi_class='ovr'))
    return {
        'macro_f1': macro_f1,
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'macro_ovr_auc': macro_ovr_auc,
        'n': int(len(y_true)),
        'max_prob_sum_err': max_sum_err,
        'per_class': [
            {'label': c, 'precision': float(precision[c]), 'recall': float(recall[c]),
             'f1': float(f1[c]), 'support': int(support[c])}
            for c in range(7)
        ],
        'cm': cm.tolist(),
    }


# =============================================================================
# Section B: Formal Training Protocol & Execution
# =============================================================================
def audit_section_b():
    res = {'passed': True, 'checks': {}, 'runs': {}, 'issues': []}
    cfg = yaml.safe_load((ROOT / 'configs/main.yaml').read_text())
    lock = load_json(MAIN / 'protocol_lock.json')

    # 1. Pretrained weights inventory & revisions
    revs = load_json(ROOT / 'configs/pretrained_revisions.json')
    inv = load_json(ROOT / 'outputs/audit/pretrained_weights.json')['files']
    pretrained_ok = True
    pretrained_details = {}
    for model, info in cfg['models'].items():
        mid = info['id']
        rev = revs[mid]
        suffix = f'models--timm--{mid}/snapshots/{rev}/model.safetensors'
        matches = [(rel, h) for rel, h in inv.items() if rel.endswith(suffix)]
        assert len(matches) == 1
        rel, expected = matches[0]
        p = ROOT / rel
        exists = p.exists()
        h_ok = exists and (sha256_file(p) == expected)
        pretrained_details[model] = {'id': mid, 'revision': rev, 'exists': exists, 'sha256_match': h_ok}
        pretrained_ok = pretrained_ok and h_ok
    res['checks']['pretrained_weights'] = pretrained_details

    # Collect pilot checkpoint hashes to ensure none mixed into formal runs
    pilot_hashes = set()
    pilot_ck_dir = ROOT / 'checkpoints/pilot'
    if pilot_ck_dir.exists():
        for p in pilot_ck_dir.rglob('*'):
            if p.is_file():
                pilot_hashes.add(sha256_file(p))
    res['checks']['pilot_checkpoint_count'] = len(pilot_hashes)

    # 2. PCA 9 candidates & tie-break & best checkpoint
    pca_search = pd.read_csv(MAIN / 'pca_search.csv')
    pca_summary = load_json(MAIN / 'PCA_LogReg_stage_summary.json')
    pca_best_path = ROOT / pca_summary['best_checkpoint']
    pca_best_sha = sha256_file(pca_best_path)
    pca_obj = joblib.load(pca_best_path)
    # Tie-break: highest validation_lesion_macro_f1, then lower dimension, then lower C
    best_row = pca_search.sort_values(
        ['validation_lesion_macro_f1', 'dimension', 'C'], ascending=[False, True, True]
    ).iloc[0]
    pca_port = load_json(ROOT / 'outputs/platform/ubuntu/pca_portability_check.json')
    res['checks']['pca'] = {
        'candidates_count': int(len(pca_search)),
        'expected_grid_match': (
            sorted(pca_search['dimension'].unique().tolist()) == [32, 64, 128]
            and sorted(pca_search['C'].unique().tolist()) == [0.1, 1.0, 10.0]
        ),
        'selected_dim': int(pca_summary['selected_dimension']),
        'selected_C': float(pca_summary['selected_C']),
        'tie_break_verified': (
            int(best_row['dimension']) == int(pca_summary['selected_dimension'])
            and float(best_row['C']) == float(pca_summary['selected_C'])
        ),
        'best_joblib_dim': int(pca_obj['dimension']),
        'best_joblib_C': float(pca_obj['C']),
        'best_joblib_not_in_pilot': pca_best_sha not in pilot_hashes,
        'pca_n_samples': int(pca_obj['pca'].n_samples_),
        'scaler_n_samples_seen': int(pca_obj['scaler'].n_samples_seen_),
        'portability_check': pca_port,
        'timing_scope': pca_summary['runtime']['timing_scope'],
        'training_selection_wall_s': pca_summary['runtime']['training_selection_wall_s'],
        'checkpoint_load_and_checks_s': pca_summary['runtime']['checkpoint_load_and_checks_s'],
    }

    # 3. Audit all 11 deep runs (9 main + 2 half)
    val_manifest = pd.read_csv(MAIN / 'val_manifest.csv')
    half_manifest_sha = sha256_file(ROOT / 'outputs/robustness/train_50pct_manifest.csv')
    full_manifest_sha = lock['manifest_sha256']['train']
    val_manifest_sha = lock['manifest_sha256']['val']

    deep_specs = [
        ('ResNet18', 'full', 0), ('ResNet18', 'full', 1), ('ResNet18', 'full', 2),
        ('DeiT-Tiny', 'full', 0), ('DeiT-Tiny', 'full', 1), ('DeiT-Tiny', 'full', 2),
        ('Swin-T', 'full', 0), ('Swin-T', 'full', 1), ('Swin-T', 'full', 2),
        ('ResNet18', 'half', 0), ('DeiT-Tiny', 'half', 0),
    ]
    seen_best_hashes = {}
    all_runs_ok = True
    for model, budget, seed in deep_specs:
        key = f'{model}_{budget}_seed{seed}'
        root_sub = 'main' if budget == 'full' else 'robustness'
        out = ROOT / f'outputs/{root_sub}/runs/{model}/seed{seed}'
        ck = ROOT / f'checkpoints/{root_sub}/{model}/seed{seed}'
        result = load_json(out / 'result.json')
        rt = load_json(out / 'runtime.json')
        ex_lock = load_json(out / 'execution_lock.json')
        obs = load_json(out / 'environment_observations.json')
        hist = pd.read_csv(out / 'training_history.csv')
        best_sha = sha256_file(ck / 'best.pt')

        # Replay cosine LR, stage schedule, early stopping & best epoch
        expected_micro = cfg['models'][model]['microbatch']
        expected_train_n = 8055 if budget == 'full' else 4012
        expected_batches = math.ceil(expected_train_n / expected_micro)
        expected_updates = math.ceil(expected_batches / (32 // expected_micro))

        best_replay, bad_replay, best_ep_replay = -1.0, 0, 0
        early_stopped_replay = False
        lr_max_err = 0.0
        stage_ok = True
        batches_ok = True
        trainable_ok = True
        for r in hist.itertuples():
            ep = int(r.epoch)
            exp_stage = 'head' if ep <= 2 else 'finetune'
            if r.stage != exp_stage:
                stage_ok = False
            if ep == 3:
                bad_replay = 0
            if exp_stage == 'head':
                lr_max_err = max(lr_max_err, abs(r.backbone_lr - 0.0), abs(r.head_lr - cfg['head_lr']))
                if int(r.trainable_parameters) != int(rt['trainable_parameters_head']):
                    trainable_ok = False
            else:
                j = ep - 2
                factor = (1.0 + math.cos(math.pi * (j - 1) / 20.0)) / 2.0
                lr_max_err = max(
                    lr_max_err,
                    abs(r.backbone_lr - cfg['backbone_lr'] * factor),
                    abs(r.head_lr - cfg['finetune_head_lr'] * factor),
                )
                if int(r.trainable_parameters) != int(rt['total_parameters']):
                    trainable_ok = False
            if int(r.batches) != expected_batches or int(r.optimizer_updates) != expected_updates:
                batches_ok = False
            if r.val_macro_f1 > best_replay:
                best_replay = r.val_macro_f1
                best_ep_replay = ep
                bad_replay = 0
            elif exp_stage == 'finetune':
                bad_replay += 1
            if int(r.bad_epochs) != bad_replay:
                stage_ok = False
            if exp_stage == 'finetune' and bad_replay >= 5:
                early_stopped_replay = True

        expected_stopped_epoch = len(hist)
        stop_reason_ok = (early_stopped_replay or expected_stopped_epoch == 22)

        # Independently check validation_image.csv -> lesion aggregation -> Macro-F1
        val_img = pd.read_csv(out / 'validation_image.csv')
        val_order_ok = (val_img['sample_id'].tolist() == val_manifest['sample_id'].tolist())
        val_les = val_img.groupby('lesion_group', sort=True).agg(
            {**{f'p{c}': 'mean' for c in range(7)}, 'label': 'first'}
        ).reset_index()
        val_m = indep_metrics(val_les['label'].values, val_les[[f'p{c}' for c in range(7)]].values)
        val_f1_err = abs(val_m['macro_f1'] - result['best_validation_macro_f1'])

        # Check manifest sha matches budget
        exp_tr_sha = full_manifest_sha if budget == 'full' else half_manifest_sha
        manifest_ok = (
            ex_lock['train_sha256'] == exp_tr_sha
            and ex_lock['val_sha256'] == val_manifest_sha
            and result['identity'] == ex_lock
        )

        # Check all artifact hashes in result.json
        artifacts_ok = all(sha256_file(ROOT / rel) == h for rel, h in result['artifacts'].items())

        # Check unique checkpoint and not pilot
        dup_ck = best_sha in seen_best_hashes
        seen_best_hashes[best_sha] = key
        not_pilot = best_sha not in pilot_hashes

        run_summary = {
            'epochs': int(len(hist)),
            'best_epoch': int(result['best_epoch']),
            'best_epoch_replayed_match': int(best_ep_replay) == int(result['best_epoch']),
            'best_val_f1_replayed_err': float(abs(best_replay - result['best_validation_macro_f1'])),
            'val_csv_indep_f1_err': float(val_f1_err),
            'val_order_ok': val_order_ok,
            'early_stopped_replayed': early_stopped_replay,
            'stop_reason_ok': stop_reason_ok,
            'stage_and_bad_epochs_ok': stage_ok,
            'lr_cosine_max_err': float(lr_max_err),
            'batches_and_updates_ok': batches_ok,
            'trainable_params_ok': trainable_ok,
            'microbatch': int(rt['microbatch']),
            'grad_accum': int(rt['gradient_accumulation']),
            'effective_batch_ok': int(rt['microbatch']) * int(rt['gradient_accumulation']) == 32,
            'BN_statistics_fixed': bool(result['BN_statistics_fixed']),
            'last_backbone_updated': bool(result['last_backbone_updated']),
            'selected_backbone_updated': bool(result['selected_backbone_updated']),
            'device': rt['device'],
            'device_name': rt['device_name'],
            'training_wall_s': float(rt['training_wall_s']),
            'cuda_peak_allocated_bytes': int(rt['cuda_peak_allocated_bytes']),
            'cuda_peak_reserved_bytes': int(rt['cuda_peak_reserved_bytes']),
            'drivers': rt.get('training_driver_versions', []),
            'env_observations_count': len(obs),
            'manifest_and_lock_ok': manifest_ok,
            'artifacts_sha256_ok': artifacts_ok,
            'best_pt_unique': not dup_ck,
            'best_pt_not_pilot': not_pilot,
        }
        res['runs'][key] = run_summary
        ok = all([
            run_summary['best_epoch_replayed_match'],
            run_summary['best_val_f1_replayed_err'] < 1e-12,
            run_summary['val_csv_indep_f1_err'] < 1e-12,
            run_summary['val_order_ok'],
            run_summary['stop_reason_ok'],
            run_summary['stage_and_bad_epochs_ok'],
            run_summary['lr_cosine_max_err'] < 1e-12,
            run_summary['batches_and_updates_ok'],
            run_summary['trainable_params_ok'],
            run_summary['effective_batch_ok'],
            run_summary['last_backbone_updated'],
            run_summary['manifest_and_lock_ok'],
            run_summary['artifacts_sha256_ok'],
            run_summary['best_pt_unique'],
            run_summary['best_pt_not_pilot'],
            run_summary['cuda_peak_allocated_bytes'] > 0,
            (run_summary['BN_statistics_fixed'] if model == 'ResNet18' else True),
        ])
        all_runs_ok = all_runs_ok and ok

    # 4. CUDA smoke & environment evidence
    env_latest = load_json(ROOT / 'outputs/platform/ubuntu/environment_latest.json')
    smoke_checks = {}
    for m in ['ResNet18', 'DeiT-Tiny', 'Swin-T']:
        sp = ROOT / f'outputs/platform/ubuntu/smoke/{m}_cuda_smoke.json'
        sd = load_json(sp)
        smoke_checks[m] = {
            'device': sd['device'],
            'microbatch': sd['microbatch'],
            'checkpoint_restore_passed': sd['checkpoint_restore_passed'],
            'head_ok': sd['stages'][0]['head_changed'] and not sd['stages'][0]['backbone_changed'],
            'finetune_ok': sd['stages'][1]['head_changed'] and sd['stages'][1]['backbone_changed'],
        }
    res['checks']['ubuntu_env'] = {
        'cuda_available': env_latest['cuda_available'],
        'cuda_backward': env_latest['cuda_backward'],
        'device': env_latest['device'],
        'torch_cuda_build': env_latest['torch_cuda_build'],
        'driver': env_latest['nvidia_driver']['stdout'],
        'precision': env_latest['execution_profile']['precision'],
        'amp': env_latest['execution_profile']['amp'],
        'tf32': env_latest['execution_profile']['tf32'],
        'deterministic': env_latest['execution_profile']['deterministic_algorithms'],
        'pip_check_rc': env_latest['pip_check']['returncode'],
    }
    res['checks']['cuda_smoke'] = smoke_checks
    res['passed'] = pretrained_ok and res['checks']['pca']['tie_break_verified'] and all_runs_ok and env_latest['cuda_backward']
    return res


# =============================================================================
# Section C: Test Lock, Hash Chain & Traceability
# =============================================================================
def audit_section_c():
    res = {'passed': True, 'checks': {}, 'timestamps': {}, 'issues': []}
    tlock_path = MAIN / 'test_checkpoint_lock.json'
    tlock = load_json(tlock_path)
    tlock_sha = sha256_file(tlock_path)
    stage_status = load_json(MAIN / 'stage_status.json')
    pca_summary = load_json(MAIN / 'PCA_LogReg_stage_summary.json')
    report_art = load_json(MAIN / 'final_report_artifacts.json')

    res['checks']['protocol_sha_match'] = (tlock['protocol_sha256'] == sha256_file(MAIN / 'protocol_lock.json'))
    res['checks']['test_manifest_sha_match'] = (tlock['test_manifest_sha256'] == sha256_file(MAIN / 'test_manifest.csv'))
    res['checks']['pca_checkpoint_sha_match'] = (
        tlock['PCA_checkpoint_sha256'] == sha256_file(ROOT / tlock['PCA_checkpoint']) == pca_summary['artifact_sha256'][tlock['PCA_checkpoint']]
    )

    # Check analysis_code_sha256 vs current files
    analysis_match = {
        rel: (sha256_file(ROOT / rel) == h)
        for rel, h in tlock['analysis_code_sha256'].items()
    }
    res['checks']['analysis_code_sha256_match'] = analysis_match

    # Check current code_identity vs all 11 deep runs
    core_files = ['run_main.py', 'configs/ubuntu.yaml', 'configs/main.yaml', 'configs/pretrained_revisions.json',
                  'src/formal_runtime.py', 'src/formal_training.py', 'src/formal_data.py', 'src/metrics.py', 'src/common.py']
    current_code_id = {p: sha256_file(ROOT / p) for p in core_files}
    runs_lock_ok = True
    runs_code_id_ok = True
    run_checks = {}
    for entry in tlock['runs']:
        m, s, b = entry['model'], entry['seed'], entry['budget']
        root_sub = 'main' if b == 'full' else 'robustness'
        out = ROOT / f'outputs/{root_sub}/runs/{m}/seed{s}'
        r_path = out / 'result.json'
        r_data = load_json(r_path)
        ck_ok = (sha256_file(ROOT / entry['checkpoint']) == entry['checkpoint_sha256'] == r_data['artifacts'][entry['checkpoint']])
        r_ok = (sha256_file(r_path) == entry['result_sha256'])
        cid_ok = (r_data['identity']['code_sha256'] == current_code_id)
        run_checks[f'{m}_{b}_seed{s}'] = {'checkpoint_sha_ok': ck_ok, 'result_sha_ok': r_ok, 'code_identity_ok': cid_ok}
        runs_lock_ok = runs_lock_ok and ck_ok and r_ok
        runs_code_id_ok = runs_code_id_ok and cid_ok
    res['checks']['locked_runs_match'] = runs_lock_ok
    res['checks']['all_runs_code_identity_matches_current'] = runs_code_id_ok
    res['checks']['run_lock_details'] = run_checks

    # Check all 12 test prediction complete.json files
    test_entries = [('PCA_LogReg', 'full', 0)] + [(r['model'], r['budget'], r['seed']) for r in tlock['runs']]
    test_complete_ok = True
    tmp_found = False
    test_details = {}
    for m, b, s in test_entries:
        tdir = MAIN / f'test/{m}_{b}_seed{s}'
        comp = load_json(tdir / 'complete.json')
        lock_ok = (comp['test_lock_sha256'] == tlock_sha)
        art_ok = all(sha256_file(ROOT / rel) == h for rel, h in comp['artifacts'].items())
        has_tmp = any(rel.endswith('.tmp') for rel in comp['artifacts'])
        tmp_found = tmp_found or has_tmp
        test_details[f'{m}_{b}_seed{s}'] = {
            'lock_sha_ok': lock_ok, 'artifacts_ok': art_ok, 'has_tmp_locked': has_tmp,
            'device': comp['device'], 'test_inference_and_load_s': comp['test_inference_and_load_s'],
            'complete_mtime': os.path.getmtime(tdir / 'complete.json'),
        }
        test_complete_ok = test_complete_ok and lock_ok and art_ok and not has_tmp
    res['checks']['all_12_test_complete_ok'] = test_complete_ok
    res['checks']['any_tmp_locked'] = tmp_found
    res['checks']['test_details'] = test_details

    # Check final_report_artifacts.json
    rep_lock_ok = (report_art['test_lock_sha256'] == tlock_sha)
    rep_src_ok = all(sha256_file(ROOT / rel) == h for rel, h in report_art['report_source_sha256'].items())
    rep_files_ok = all(sha256_file(ROOT / rel) == h for rel, h in report_art['files'].items())
    res['checks']['final_report_artifacts'] = {
        'test_lock_sha_ok': rep_lock_ok,
        'report_source_sha_ok': rep_src_ok,
        'all_files_sha_ok': rep_files_ok,
        'file_count': len(report_art['files']),
    }

    # Timestamps (auxiliary evidence only)
    train_end_mtimes = {}
    for entry in tlock['runs']:
        m, s, b = entry['model'], entry['seed'], entry['budget']
        root_sub = 'main' if b == 'full' else 'robustness'
        p = ROOT / f'outputs/{root_sub}/runs/{m}/seed{s}/result.json'
        train_end_mtimes[f'{m}_{b}_seed{s}'] = os.path.getmtime(p)
    tlock_mtime = os.path.getmtime(tlock_path)
    min_test_mtime = min(v['complete_mtime'] for v in test_details.values())
    max_train_mtime = max(train_end_mtimes.values())
    res['timestamps'] = {
        'max_train_result_mtime': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(max_train_mtime)),
        'test_checkpoint_lock_mtime': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(tlock_mtime)),
        'min_test_complete_mtime': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(min_test_mtime)),
        'chronological_order_ok_auxiliary': (max_train_mtime <= tlock_mtime <= min_test_mtime),
    }

    # Stage exit verification audit
    exit_audit = {}
    for st, info in stage_status['stages'].items():
        exit_audit[st] = {
            'status': info.get('status'),
            'pid': info.get('pid'),
            'process_state': info.get('process_state'),
            'process_exit_verified': info.get('process_exit_verified'),
            'started_at': info.get('started_at'),
            'completed_at': info.get('completed_at'),
        }
    res['checks']['stage_exit_status'] = exit_audit

    # Check console logs for verify-stage / verify-test evidence
    console_logs = {}
    for logname in ['ResNet18_full_console.log', 'DeiT-Tiny_full_console.log', 'Swin-T_full_console.log',
                    'ResNet18_half_console.log', 'DeiT-Tiny_half_console.log', 'final_test_console.log']:
        lp = ROOT / 'outputs/platform/ubuntu' / logname
        if lp.exists():
            txt = lp.read_text()
            console_logs[logname] = {
                'exists': True,
                'has_exit_message': ('has finished and exited' in txt or 'process has exited' in txt),
                'tail': txt.strip().splitlines()[-3:],
            }
        else:
            console_logs[logname] = {'exists': False}
    res['checks']['console_logs'] = console_logs

    res['passed'] = all([
        res['checks']['protocol_sha_match'],
        res['checks']['test_manifest_sha_match'],
        res['checks']['pca_checkpoint_sha_match'],
        all(analysis_match.values()),
        runs_lock_ok,
        runs_code_id_ok,
        test_complete_ok,
        rep_lock_ok, rep_src_ok, rep_files_ok,
    ])
    return res


# =============================================================================
# Section D: Independent Metric & Paired Stratified Bootstrap Recomputation
# =============================================================================
def audit_section_d():
    res = {'passed': True, 'checks': {}, 'recomputed': {}, 'errors': {}}
    test_manifest = pd.read_csv(MAIN / 'test_manifest.csv')
    tlock = load_json(MAIN / 'test_checkpoint_lock.json')
    entries = [('PCA_LogReg', 'full', 0)] + [(r['model'], r['budget'], r['seed']) for r in tlock['runs']]

    official_metrics = pd.read_csv(MAIN / 'final_metrics.csv')
    official_class = pd.read_csv(MAIN / 'final_class_metrics.csv')
    official_summary = pd.read_csv(MAIN / 'final_metrics_summary.csv')
    official_main_table = pd.read_csv(MAIN / 'main_result_table.csv')
    official_boot = pd.read_csv(MAIN / 'bootstrap/paired_macro_f1_summary.csv')
    official_draws = np.load(MAIN / 'bootstrap/paired_macro_f1_draws.npz')

    max_metric_err = 0.0
    max_class_err = 0.0
    max_lesion_prob_err = 0.0
    all_cm_exact = True
    all_pred_valid = True

    lesion_preds_for_boot = {}
    ref_lesions = None
    recomputed_rows = []

    for model, budget, seed in entries:
        tdir = MAIN / f'test/{model}_{budget}_seed{seed}'
        img_df = pd.read_csv(tdir / 'test_image.csv')
        les_df = pd.read_csv(tdir / 'test_lesion.csv').sort_values('lesion_group').reset_index(drop=True)

        # 1. Alignment with test_manifest
        align_ok = (
            len(img_df) == len(test_manifest) == 1227
            and img_df['sample_id'].tolist() == test_manifest['sample_id'].tolist()
            and img_df['lesion_group'].tolist() == test_manifest['lesion_group'].tolist()
            and img_df['label'].tolist() == test_manifest['label'].tolist()
        )
        all_pred_valid = all_pred_valid and align_ok

        img_probs = img_df[[f'p{c}' for c in range(7)]].values
        img_pred_col_ok = bool(np.array_equal(img_df['prediction'].values, np.argmax(img_probs, axis=1)))
        all_pred_valid = all_pred_valid and img_pred_col_ok

        # 2. Independent lesion aggregation: mean probabilities within lesion_group, then argmax
        assert img_df.groupby('lesion_group')['label'].nunique().max() == 1
        re_les = img_df.groupby('lesion_group', sort=True).agg(
            {**{f'p{c}': 'mean' for c in range(7)}, 'label': 'first'}
        ).reset_index()
        re_les_probs = re_les[[f'p{c}' for c in range(7)]].values
        saved_les_probs = les_df[[f'p{c}' for c in range(7)]].values
        assert re_les['lesion_group'].tolist() == les_df['lesion_group'].tolist()
        assert re_les['label'].tolist() == les_df['label'].tolist()
        prob_err = float(np.max(np.abs(re_les_probs - saved_les_probs)))
        max_lesion_prob_err = max(max_lesion_prob_err, prob_err)
        les_pred_col_ok = bool(np.array_equal(les_df['prediction'].values, np.argmax(re_les_probs, axis=1)))
        all_pred_valid = all_pred_valid and les_pred_col_ok

        if ref_lesions is None:
            ref_lesions = re_les[['lesion_group', 'label']].copy()
        else:
            assert ref_lesions.equals(re_les[['lesion_group', 'label']])
        lesion_preds_for_boot[(model, budget, seed)] = np.argmax(re_les_probs, axis=1)

        # 3. Recompute metrics for both image and lesion units
        for unit, y_arr, p_arr in [('image', img_df['label'].values, img_probs),
                                   ('lesion', re_les['label'].values, re_les_probs)]:
            m = indep_metrics(y_arr, p_arr)
            recomputed_rows.append({
                'model': model, 'budget': budget, 'seed': seed, 'unit': unit,
                'n': m['n'], 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'],
                'balanced_accuracy': m['balanced_accuracy'], 'macro_ovr_auc': m['macro_ovr_auc'],
            })
            # Compare against final_metrics.csv
            off_row = official_metrics[
                (official_metrics['model'] == model) & (official_metrics['budget'] == budget)
                & (official_metrics['seed'] == seed) & (official_metrics['unit'] == unit)
            ]
            assert len(off_row) == 1
            off_row = off_row.iloc[0]
            for k in ['macro_f1', 'accuracy', 'balanced_accuracy', 'macro_ovr_auc']:
                max_metric_err = max(max_metric_err, abs(m[k] - float(off_row[k])))

            # Compare confusion matrix
            saved_cm = load_json(tdir / f'test_{unit}_confusion.json')
            if saved_cm != m['cm']:
                all_cm_exact = False

            # Compare per-class metrics
            off_cls = official_class[
                (official_class['model'] == model) & (official_class['budget'] == budget)
                & (official_class['seed'] == seed) & (official_class['unit'] == unit)
            ].sort_values('label')
            assert len(off_cls) == 7
            for pc, (_, orow) in zip(m['per_class'], off_cls.iterrows()):
                for k in ['precision', 'recall', 'f1']:
                    max_class_err = max(max_class_err, abs(pc[k] - float(orow[k])))
                assert pc['support'] == int(orow['support'])

    recomp_df = pd.DataFrame(recomputed_rows)

    # 4. Seed summary (mean & ddof=1 SD) vs final_metrics_summary.csv
    max_summary_err = 0.0
    for (model, budget, unit), g in recomp_df.groupby(['model', 'budget', 'unit']):
        off_s = official_summary[
            (official_summary['model'] == model) & (official_summary['budget'] == budget)
            & (official_summary['unit'] == unit)
        ]
        assert len(off_s) == 1
        off_s = off_s.iloc[0]
        for k in ['macro_f1', 'accuracy', 'balanced_accuracy', 'macro_ovr_auc']:
            mean_val = float(g[k].mean())
            max_summary_err = max(max_summary_err, abs(mean_val - float(off_s[f'{k}_mean'])))
            if len(g) > 1:
                sd_ddof1 = float(g[k].std(ddof=1))
                max_summary_err = max(max_summary_err, abs(sd_ddof1 - float(off_s[f'{k}_sd'])))
            else:
                assert pd.isna(off_s[f'{k}_sd'])

    # 5. Independent 2,000-repeat class-stratified paired lesion bootstrap
    y_les = ref_lesions['label'].values
    by_class = [np.flatnonzero(y_les == c) for c in range(7)]

    def fast_macro_f1(y_vec, pred_vec):
        # Independent 7x7 confusion matrix via 2D histogram / bincount
        counts = np.bincount(y_vec * 7 + pred_vec, minlength=49).reshape(7, 7)
        tp = np.diag(counts).astype(float)
        row_sum = counts.sum(axis=1)
        col_sum = counts.sum(axis=0)
        denom = row_sum + col_sum
        f1 = np.divide(2.0 * tp, denom, out=np.zeros(7), where=denom > 0)
        return float(f1.mean())

    def eval_all(idx):
        f1s = {k: fast_macro_f1(y_les[idx], p[idx]) for k, p in lesion_preds_for_boot.items()}
        avg = {
            'PCA_LogReg': f1s[('PCA_LogReg', 'full', 0)],
            'ResNet18': (f1s[('ResNet18', 'full', 0)] + f1s[('ResNet18', 'full', 1)] + f1s[('ResNet18', 'full', 2)]) / 3.0,
            'DeiT-Tiny': (f1s[('DeiT-Tiny', 'full', 0)] + f1s[('DeiT-Tiny', 'full', 1)] + f1s[('DeiT-Tiny', 'full', 2)]) / 3.0,
            'Swin-T': (f1s[('Swin-T', 'full', 0)] + f1s[('Swin-T', 'full', 1)] + f1s[('Swin-T', 'full', 2)]) / 3.0,
        }
        # Also verify primary effect explicitly as mean of seed-paired differences
        primary_diff_mean = float(np.mean([
            f1s[('DeiT-Tiny', 'full', s)] - f1s[('ResNet18', 'full', s)] for s in [0, 1, 2]
        ]))
        assert abs(primary_diff_mean - (avg['DeiT-Tiny'] - avg['ResNet18'])) < 1e-15
        d100 = f1s[('DeiT-Tiny', 'full', 0)] - f1s[('ResNet18', 'full', 0)]
        d50 = f1s[('DeiT-Tiny', 'half', 0)] - f1s[('ResNet18', 'half', 0)]
        return {
            'main_PCA_LogReg_MacroF1': avg['PCA_LogReg'],
            'main_ResNet18_MacroF1': avg['ResNet18'],
            'main_DeiT-Tiny_MacroF1': avg['DeiT-Tiny'],
            'main_Swin-T_MacroF1': avg['Swin-T'],
            'main_DeiT-Tiny_minus_ResNet18': primary_diff_mean,
            'main_Swin-T_minus_ResNet18': avg['Swin-T'] - avg['ResNet18'],
            'main_Swin-T_minus_DeiT-Tiny': avg['Swin-T'] - avg['DeiT-Tiny'],
            'main_ResNet18_minus_PCA_LogReg': avg['ResNet18'] - avg['PCA_LogReg'],
            'main_DeiT-Tiny_minus_PCA_LogReg': avg['DeiT-Tiny'] - avg['PCA_LogReg'],
            'main_Swin-T_minus_PCA_LogReg': avg['Swin-T'] - avg['PCA_LogReg'],
            'robustness_delta100_seed0': d100,
            'robustness_delta50_seed0': d50,
            'robustness_change_delta50_minus_delta100_seed0': d50 - d100,
        }

    point = eval_all(np.arange(len(y_les)))
    rng0 = np.random.default_rng(0)
    re_draws = {k: np.empty(2000, dtype=float) for k in point}
    for i in range(2000):
        idx = np.concatenate([rng0.choice(ix, len(ix), replace=True) for ix in by_class])
        vals = eval_all(idx)
        for k, v in vals.items():
            re_draws[k][i] = v

    # Compare against official bootstrap summary and draws
    max_boot_point_err = 0.0
    max_boot_ci_err = 0.0
    max_boot_draw_err = 0.0
    boot_table = {}
    for row in official_boot.itertuples():
        k = row.comparison
        est = point[k]
        lo = float(np.quantile(re_draws[k], 0.025))
        hi = float(np.quantile(re_draws[k], 0.975))
        max_boot_point_err = max(max_boot_point_err, abs(est - row.estimate))
        max_boot_ci_err = max(max_boot_ci_err, abs(lo - row.ci_lower), abs(hi - row.ci_upper))
        max_boot_draw_err = max(max_boot_draw_err, float(np.max(np.abs(re_draws[k] - official_draws[k]))))
        boot_table[k] = {'estimate': est, 'ci_lower': lo, 'ci_upper': hi}

    # Independent second bootstrap seed (seed=2026) stability check
    rng_alt = np.random.default_rng(2026)
    alt_primary = np.empty(2000, dtype=float)
    for i in range(2000):
        idx = np.concatenate([rng_alt.choice(ix, len(ix), replace=True) for ix in by_class])
        alt_primary[i] = eval_all(idx)['main_DeiT-Tiny_minus_ResNet18']
    alt_primary_ci = [float(np.quantile(alt_primary, 0.025)), float(np.quantile(alt_primary, 0.975))]

    # Check main_result_table.csv against recomputed values
    max_main_table_err = 0.0
    for row in official_main_table.itertuples():
        m = row.model
        g = recomp_df[(recomp_df['model'] == m) & (recomp_df['budget'] == 'full') & (recomp_df['unit'] == 'lesion')]
        max_main_table_err = max(max_main_table_err, abs(float(g['macro_f1'].mean()) - row.macro_f1_mean))
        max_main_table_err = max(max_main_table_err, abs(boot_table[f'main_{m}_MacroF1']['ci_lower'] - row.macro_f1_ci_lower))
        max_main_table_err = max(max_main_table_err, abs(boot_table[f'main_{m}_MacroF1']['ci_upper'] - row.macro_f1_ci_upper))

    res['checks'] = {
        'all_predictions_valid_and_aligned': all_pred_valid,
        'all_24_confusion_matrices_exact': all_cm_exact,
        'lesion_count': int(len(y_les)),
        'image_count': int(len(test_manifest)),
        'sd_definition_verified': 'sample SD (ddof=1)',
        'alt_seed_2026_primary_ci': alt_primary_ci,
    }
    res['errors'] = {
        'max_lesion_prob_aggregation_err': max_lesion_prob_err,
        'max_metric_err_vs_final_metrics_csv': max_metric_err,
        'max_class_metric_err_vs_final_class_csv': max_class_err,
        'max_summary_err_vs_final_metrics_summary_csv': max_summary_err,
        'max_main_table_err_vs_main_result_table_csv': max_main_table_err,
        'max_boot_point_err': max_boot_point_err,
        'max_boot_ci_err': max_boot_ci_err,
        'max_boot_draw_err_vs_npz': max_boot_draw_err,
        'tolerance': 1e-12,
    }
    res['recomputed']['bootstrap'] = boot_table
    res['recomputed']['per_run_lesion_macro_f1'] = {
        f'{r["model"]}_{r["budget"]}_seed{r["seed"]}': r['macro_f1']
        for r in recomputed_rows if r['unit'] == 'lesion'
    }
    res['passed'] = (
        all_pred_valid
        and all_cm_exact
        and max_lesion_prob_err < 1e-12
        and max_metric_err < 1e-12
        and max_class_err < 1e-12
        and max_summary_err < 1e-12
        and max_main_table_err < 1e-12
        and max_boot_point_err < 1e-12
        and max_boot_ci_err < 1e-12
        and max_boot_draw_err < 1e-12
    )
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'section_a': audit_section_a(),
        'section_b': audit_section_b(),
        'section_c': audit_section_c(),
        'section_d': audit_section_d(),
    }
    out_path = OUT_DIR / 'verify_all_output.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for k in ['section_a', 'section_b', 'section_c', 'section_d']:
        print(f'{k}: passed={report[k]["passed"]}')
    print('Section D max errors:', json.dumps(report['section_d']['errors'], indent=2))
    print('Section D bootstrap:', json.dumps(report['section_d']['recomputed']['bootstrap'], indent=2))
    print('Section C timestamps:', json.dumps(report['section_c']['timestamps'], indent=2))


if __name__ == '__main__':
    main()
