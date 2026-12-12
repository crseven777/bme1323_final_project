"""Read-only preflight and immutable manifests for the staged formal experiment."""
import hashlib
import importlib.metadata
from itertools import combinations
import json
import os
import platform
import sys
import time
import numpy as np
import pandas as pd
import yaml
from medmnist import INFO
from .common import ROOT, command, dump, sha
from .data import ANALYSIS, DX, REPO, SPLITS, Union, counts

MAIN = ROOT / 'outputs/main'
STAGES = ['PCA_LogReg', 'ResNet18', 'DeiT-Tiny', 'Swin-T',
          'ResNet18_50pct', 'DeiT-Tiny_50pct', 'test_statistics']

def config():
    return yaml.safe_load((ROOT / 'configs/main.yaml').read_text())

def frozen_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f'Refusing to change locked file: {path}')
    else:
        path.write_text(text)

def environment(tag):
    import torch
    data = {'tag': tag, 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'pid': os.getpid(),
        'python': sys.version, 'executable': sys.executable, 'architecture': platform.machine(),
        'platform': platform.platform(), 'mps_built': torch.backends.mps.is_built(),
        'mps_available': torch.backends.mps.is_available(),
        'system_python': command(['/usr/bin/python3', '--version']),
        'pip_check': command([sys.executable, '-m', 'pip', 'check']),
        'memory_pressure': command(['memory_pressure', '-Q']),
        'swap': command(['sysctl', 'vm.swapusage']),
        'versions': {p: importlib.metadata.version(p) for p in ['torch', 'torchvision', 'timm', 'medmnist',
                     'numpy', 'scipy', 'scikit-learn', 'pandas', 'pillow', 'psutil']}}
    assert data['architecture'] == 'arm64' and data['pip_check']['returncode'] == 0
    try:
        x = torch.randn(8, 8, device='mps', requires_grad=True)
        x.square().mean().backward()
        torch.mps.synchronize()
        data['mps_backward'] = {'passed': bool(torch.isfinite(x.grad).all().item()), 'device': str(x.device)}
    except Exception as exc:
        data['mps_backward'] = {'passed': False, 'error': repr(exc)}
    dump(MAIN / f'preflight/environment_{tag}.json', data)
    print('Environment:', data['architecture'], 'MPS:', data['mps_available'], 'backward:', data['mps_backward'], flush=True)
    return data

def prepare():
    """Verify raw pixels/labels, supplied indices, group unions and split priority.

    Test pixels/labels are accessed for integrity/grouping only, never inference.
    This does not rerun models or overwrite any Pilot/audit artifact.
    """
    MAIN.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cfg = config()
    audit_path = ROOT / 'outputs/audit/data_audit_report.json'
    prior = json.loads(audit_path.read_text())
    assert prior['mapping_verification']['reliable']
    source = ROOT / 'data/dermamnist_224.npz'
    assert sha(source, 'md5') == INFO['dermamnist']['MD5_224'] == prior['md5']
    assert sha(source) == prior['sha256']
    for rel, digest in prior['metadata_sha256'].items():
        assert sha(ROOT / rel) == digest, f'Metadata changed: {rel}'
    weights = json.loads((ROOT / 'outputs/audit/pretrained_weights.json').read_text())
    for rel, digest in weights['files'].items():
        if '/snapshots/' in rel:
            assert sha(ROOT / rel) == digest, f'Pretrained weights changed: {rel}'
    verification = pd.read_csv(ROOT / 'outputs/audit/cross_resolution_index_verification.csv')
    assert len(verification) == 10015 and verification.sample_id.nunique() == 10015
    assert verification.nearest_same_group.all() and verification.own_index_rmse_0_255.max() <= 12
    f = pd.read_csv(ROOT / 'outputs/audit/split_manifest.csv')
    assert len(f) == 10015 and f.sample_id.nunique() == 10015
    assert f.image_id.nunique() == 10015 and f.lesion_group.notna().all()
    mapping = pd.read_csv(ANALYSIS / 'dermamnist_split_info.csv').rename(
        columns={'split': 'official_split', 'index': 'original_index'})
    joined = f.merge(mapping, on=['official_split', 'original_index'], validate='one_to_one', suffixes=('', '_reference'))
    assert (joined.image_id == joined.image_id_reference).all()
    ham = pd.read_csv(ANALYSIS / 'HAM10000_metadata.csv')
    joined = f.merge(ham[['image_id', 'lesion_id', 'dx']], on='image_id', validate='one_to_one', suffixes=('', '_reference'))
    assert (joined.lesion_id == joined.lesion_id_reference).all()
    assert (joined.dx_reference.map(DX) == joined.label).all()
    union = Union(f.image_id)
    for _, g in f.groupby('lesion_id'):
        for image in g.image_id.iloc[1:]:
            union.join(g.image_id.iloc[0], image)
    pair_path = REPO / 'DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv'
    for row in pd.read_csv(pair_path).itertuples():
        union.join(row.from_img.split('.')[0], row.to_img.split('.')[0])
    for _, g in f.groupby('pixel_sha256'):
        for image in g.image_id.iloc[1:]:
            union.join(g.image_id.iloc[0], image)
    assert (f.image_id.map(union.find) == f.lesion_group).all()
    assert f.groupby('lesion_group').label.nunique().max() == 1
    priority = f.groupby('lesion_group').official_split.transform(lambda x: min(x, key=SPLITS.index))
    assert (priority == f.clean_split).all()
    overlaps = {f'{a}-{b}': len(set(f.loc[f.clean_split == a, 'lesion_group']) & set(
        f.loc[f.clean_split == b, 'lesion_group'])) for a, b in combinations(SPLITS, 2)}
    assert not any(overlaps.values())
    # Compare all stored uint8 pixels to official NPZ and recorded per-image SHA.
    with np.load(source) as z:
        for split in SPLITS:
            x, y = z[f'{split}_images'], z[f'{split}_labels'].ravel()
            array = np.load(ROOT / f'data/{split}_images.npy', mmap_mode='r')
            rows = f.loc[f.official_split == split].sort_values('original_index')
            assert np.array_equal(rows.original_index, np.arange(len(x)))
            assert x.shape == array.shape == (len(rows), 224, 224, 3) and x.dtype == array.dtype == np.uint8
            assert np.array_equal(rows.label.values, y)
            for begin in range(0, len(x), 128):
                assert np.array_equal(x[begin:begin+128], array[begin:begin+128])
            assert rows.pixel_sha256.tolist() == [hashlib.sha256(im.tobytes()).hexdigest() for im in array]
            del x, y, array
    manifest_hashes = {}
    for split in SPLITS:
        frame = f.loc[f.clean_split == split].sort_values(['official_split', 'original_index']).reset_index(drop=True)
        assert set(frame.label) == set(range(7))
        path = MAIN / f'{split}_manifest.csv'
        frozen_text(path, frame.to_csv(index=False))
        manifest_hashes[split] = sha(path)
    val = pd.read_csv(MAIN / 'val_manifest.csv')
    pilot_val = pd.read_csv(ROOT / 'outputs/pilot/pilot_val_manifest.csv')
    assert val.sample_id.tolist() == pilot_val.sample_id.tolist()
    report = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'passed': True,
        'preflight_wall_s': time.perf_counter()-start, 'npz_md5': prior['md5'], 'npz_sha256': prior['sha256'],
        'counts': counts(f, 'clean_split'), 'clean_group_overlaps': overlaps,
        'index_join_all_10015_rows': True, 'raw_224_npy_npz_pixels_and_sha_verified': True,
        'lesion_and_confirmed_duplicate_unions_replayed': True, 'priority_rule_replayed': True,
        'cross_resolution_evidence': prior['mapping_verification'],
        'test_access': 'Integrity and grouping only; no test model inference or performance.',
        'manifest_sha256': manifest_hashes, 'pilot_validation_unchanged': True,
        'acceptance_report_sha256': sha(ROOT / 'outputs/acceptance_gemini/acceptance_report_zh.md'),
        'limitations': 'Known corrected lesion groups independent; patient independence and unknown duplicates not established.'}
    dump(MAIN / 'preflight/data_checks.json', report)
    protocol = {'experiment': 'main', 'configuration': cfg,
        'config_sha256': sha(ROOT / 'configs/main.yaml'), 'manifest_sha256': manifest_hashes,
        'source_npz_sha256': prior['sha256'], 'source_split_manifest_sha256': sha(ROOT / 'outputs/audit/split_manifest.csv'),
        'metadata_sha256': prior['metadata_sha256'], 'audit_report_sha256': sha(audit_path),
        'pretrained_revisions': json.loads((ROOT / 'configs/pretrained_revisions.json').read_text()),
        'pretrained_weight_inventory_sha256': sha(ROOT / 'outputs/audit/pretrained_weights.json'),
        'requirements_sha256': sha(ROOT / 'requirements-lock.txt'),
        'stage_order': STAGES, 'test_requires_separate_user_authorization': True,
        'training_initialization': 'Each deep run starts from pinned public ImageNet weights, never Pilot checkpoints',
        'pca_grid': 'Unchanged [32,64,128] x [0.1,1,10]; no boundary extension',
        'code_identity': 'Per-stage source hashes saved separately; protocol and manifest hashes immutable'}
    frozen_text(MAIN / 'protocol_lock.json', json.dumps(protocol, indent=2, ensure_ascii=False) + '\n')
    print('Preflight passed:', {s: (v['images'], v['groups']) for s, v in report['counts'].items()}, flush=True)
    return protocol

def manifests():
    protocol = json.loads((MAIN / 'protocol_lock.json').read_text())
    assert sha(ROOT / 'configs/main.yaml') == protocol['config_sha256']
    result = []
    # No test features are passed to any model during training stages.
    for split in ['train', 'val']:
        p = MAIN / f'{split}_manifest.csv'
        assert sha(p) == protocol['manifest_sha256'][split]
        result.append(pd.read_csv(p))
    assert not set(result[0].sample_id) & set(result[1].sample_id)
    assert not set(result[0].lesion_group) & set(result[1].lesion_group)
    return result

def update_status(stage, status, **extra):
    path = MAIN / 'stage_status.json'
    state = json.loads(path.read_text()) if path.exists() else {
        'stages': {s: {'status': 'awaiting_user_start'} for s in STAGES},
        'automatic_next_stage': False, 'background_queue': False, 'test_started': False}
    state['stages'][stage].update(status=status, **extra)
    state['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    dump(path, state)
    return state
