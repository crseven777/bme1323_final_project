"""Dataset integrity/group audit only. No test inference or test performance."""
import hashlib
import json
from itertools import combinations
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from medmnist import INFO, __version__ as medmnist_version
from .common import ROOT, command, dump, sha

REPO = ROOT / 'data/metadata/Corrected-Skin-Image-Datasets'
ANALYSIS = REPO / 'DermaMNIST/DermaMNIST_Analysis'
SPLITS = ['train', 'val', 'test']
DX = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}

class Union:
    def __init__(self, values):
        self.parent = {v: v for v in values}
    def find(self, v):
        if self.parent[v] != v:
            self.parent[v] = self.find(self.parent[v])
        return self.parent[v]
    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)

def load_images():
    return {s: np.load(ROOT / f'data/{s}_images.npy', mmap_mode='r') for s in SPLITS}

def images_for(frame, arrays):
    return np.stack([arrays[r.official_split][r.original_index] for r in frame.itertuples()])

def counts(df, split_col):
    return {s: {'images': len(g), 'classes': {int(k): int(v) for k, v in g.label.value_counts().sort_index().items()},
                'groups': int(g.lesion_group.nunique()) if 'lesion_group' in g else None,
                'group_classes': {int(k): int(v) for k, v in g.drop_duplicates('lesion_group').label.value_counts().sort_index().items()}
                if 'lesion_group' in g and g.lesion_group.notna().all() else None}
            for s, g in df.groupby(split_col)}

def audit(cfg):
    npz_path = ROOT / 'data/dermamnist_224.npz'
    assert npz_path.exists(), 'Download official 224 NPZ before audit.'
    info = INFO['dermamnist']
    md5 = sha(npz_path, 'md5')
    assert md5 == info['MD5_224'], (md5, info['MD5_224'])
    report = {'source': info['url_224'], 'medmnist_version': medmnist_version,
              'md5': md5, 'sha256': sha(npz_path), 'labels': info['label'],
              'repository_commit': command(['git', '-C', str(REPO), 'rev-parse', 'HEAD'])['stdout'],
              'test_access': 'Metadata, hashes, cross-resolution matching, grouping only; no test model inference.'}
    records, shapes = [], {}
    with np.load(npz_path) as z:
        for s in SPLITS:
            x, y = z[f'{s}_images'], z[f'{s}_labels'].ravel()
            assert x.shape == (info['n_samples'][s], 224, 224, 3) and x.dtype == np.uint8
            shapes[s] = {'images': list(x.shape), 'labels': list(z[f'{s}_labels'].shape),
                         'flattened_labels': list(y.shape), 'dtype': str(x.dtype)}
            np.save(ROOT / f'data/{s}_images.npy', x)
            for i, (im, label) in enumerate(zip(x, y)):
                records.append({'official_split': s, 'original_index': i, 'label': int(label),
                                'pixel_sha256': hashlib.sha256(im.tobytes()).hexdigest()})
            del x, y
    report['arrays'] = shapes
    frame = pd.DataFrame(records)
    frame['sample_id'] = frame.official_split + ':' + frame.original_index.astype(str)
    report['official_counts'] = counts(frame, 'official_split')
    dup = frame[frame.duplicated('pixel_sha256', keep=False)]
    dup.to_csv(ROOT / 'outputs/audit/pixel_duplicates.csv', index=False)
    report['pixel_duplicate_images'] = len(dup)
    report['pixel_duplicate_groups'] = dup.pixel_sha256.nunique()
    report['pixel_label_conflicts'] = int((dup.groupby('pixel_sha256').label.nunique() > 1).sum())
    report['pixel_cross_split_groups'] = int((dup.groupby('pixel_sha256').official_split.nunique() > 1).sum())
    mapping_file = ANALYSIS / 'dermamnist_split_info.csv'
    ham_file = ANALYSIS / 'HAM10000_metadata.csv'
    pair_file = REPO / 'DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv'
    reference_path = ANALYSIS / 'NPZ_files/dermamnist_original.npz'
    report['metadata_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in
                                 [mapping_file, ham_file, pair_file, reference_path]}
    mapping = pd.read_csv(mapping_file).rename(columns={'split': 'official_split', 'index': 'original_index'})
    metadata = pd.read_csv(ham_file)
    assert len(mapping) == len(frame) and not mapping.duplicated(['official_split', 'original_index']).any()
    assert mapping.image_id.nunique() == len(frame)
    frame = frame.merge(mapping, on=['official_split', 'original_index'], validate='one_to_one')
    frame = frame.merge(metadata[['image_id', 'lesion_id', 'dx']], on='image_id', validate='one_to_one')
    assert len(frame) == 10015 and frame.lesion_id.notna().all()
    report['metadata_label_mismatches'] = int((frame.dx.map(DX) != frame.label).sum())
    union = Union(frame.image_id.tolist())
    for _, g in frame.groupby('lesion_id'):
        for v in g.image_id.iloc[1:]:
            union.join(g.image_id.iloc[0], v)
    pairs = pd.read_csv(pair_file)
    for row in pairs.itertuples():
        union.join(row.from_img.split('.')[0], row.to_img.split('.')[0])
    for _, g in dup.groupby('pixel_sha256'):
        ids = frame.set_index('sample_id').loc[g.sample_id, 'image_id'].tolist()
        for v in ids[1:]:
            union.join(ids[0], v)
    frame['lesion_group'] = frame.image_id.map(union.find)
    report['official_group_counts'] = counts(frame, 'official_split')
    report['confirmed_duplicate_pairs'] = len(pairs)
    # Independently compare each 224 index with the official-MD5 28 reference.
    # CSV row order is never used. A conservative global content check may fail,
    # in which case all training stays exploratory on official train/validation.
    reference_md5 = sha(reference_path, 'md5')
    report['reference28_md5'] = reference_md5
    assert reference_md5 == info['MD5'], 'Reference does not match official 28 MD5.'
    arrays = load_images()
    refs, downs, small_refs, small_downs = [], [], [], []
    with np.load(reference_path) as z:
        # Load each compressed reference array once, not for every row.
        ref_arrays = {s: z[f'{s}_images'] for s in SPLITS}
        ref_labels = {s: z[f'{s}_labels'].ravel() for s in SPLITS}
        for row in frame.itertuples():
            ref = ref_arrays[row.official_split][row.original_index]
            assert ref_labels[row.official_split][row.original_index] == row.label
            down = np.asarray(Image.fromarray(arrays[row.official_split][row.original_index]).resize((28, 28), Image.Resampling.BILINEAR))
            refs.append(ref)
            downs.append(down)
            small_refs.append(np.asarray(Image.fromarray(ref).resize((8, 8), Image.Resampling.BILINEAR)).ravel())
            small_downs.append(np.asarray(Image.fromarray(down).resize((8, 8), Image.Resampling.BILINEAR)).ravel())
    refs, downs = np.asarray(refs, dtype=np.float32), np.asarray(downs, dtype=np.float32)
    with threadpool_limits(limits=4):
        nn = NearestNeighbors(n_neighbors=5, algorithm='brute').fit(np.asarray(small_refs, dtype=np.float32))
        neighbors = nn.kneighbors(np.asarray(small_downs, dtype=np.float32), return_distance=False)
    nearest, rmses = [], []
    for i, candidates in enumerate(neighbors):
        errors = np.sqrt(np.mean((refs[candidates] - downs[i]) ** 2, axis=(1, 2, 3)))
        nearest.append(candidates[errors.argmin()])
        rmses.append(float(np.sqrt(np.mean((refs[i] - downs[i]) ** 2))))
    nearest = np.asarray(nearest)
    same_group = frame.lesion_group.values[nearest] == frame.lesion_group.values
    match = frame[['sample_id', 'image_id', 'lesion_group']].copy()
    match['nearest_reference_sample_id'] = frame.sample_id.values[nearest]
    match['nearest_same_index'] = nearest == np.arange(len(frame))
    match['nearest_same_group'] = same_group
    match['own_index_rmse_0_255'] = rmses
    match.to_csv(ROOT / 'outputs/audit/cross_resolution_index_verification.csv', index=False)
    reliable = bool(same_group.all() and max(rmses) <= 12 and report['metadata_label_mismatches'] == 0)
    report['mapping_verification'] = {'strategy': 'Explicit split/index join + all labels + global cross-resolution top-5 8x8 search refined at 28x28; official reference MD5. Accept all rows nearest same corrected group and own-index RMSE <=12/255.',
                                      'exact_index_nearest': int(match.nearest_same_index.sum()),
                                      'same_group_nearest': int(same_group.sum()),
                                      'max_own_rmse': max(rmses), 'median_own_rmse': float(np.median(rmses)),
                                      'reliable': reliable,
                                      'limitation': 'Cross-resolution content agreement validates supplied index mapping; it is not a reconstruction from original HAM10000 JPEGs.'}
    report['original_group_overlaps'] = {f'{a}-{b}': len(set(frame.loc[frame.official_split == a, 'lesion_group']) & set(frame.loc[frame.official_split == b, 'lesion_group'])) for a, b in combinations(SPLITS, 2)}
    conflicts = frame.groupby('lesion_group').label.nunique()
    bad = set(conflicts[conflicts > 1].index)
    frame[frame.lesion_group.isin(bad)].to_csv(ROOT / 'outputs/audit/group_label_conflicts.csv', index=False)
    report['conflicting_groups_excluded'] = len(bad)
    if reliable:
        frame['clean_split'] = frame.groupby('lesion_group').official_split.transform(
            lambda x: min(x, key=SPLITS.index))
        frame.loc[frame.lesion_group.isin(bad), 'clean_split'] = 'excluded_conflict'
        report['analysis_status'] = 'lesion-independent within available corrected groups; patient independence unknown'
    else:
        frame['clean_split'] = frame.official_split
        frame['candidate_lesion_group'] = frame.lesion_group
        frame['lesion_group'] = None
        report['analysis_status'] = 'exploratory pilot; lesion independence unresolved; formal independent evaluation blocked'
    moved = frame[frame.clean_split != frame.official_split]
    moved.to_csv(ROOT / 'outputs/audit/split_movements.csv', index=False)
    report['movement_counts'] = moved.groupby(['official_split', 'clean_split']).size().to_dict()
    report['movement_counts'] = {str(k): int(v) for k, v in report['movement_counts'].items()}
    report['final_counts'] = counts(frame, 'clean_split')
    report['clean_group_overlaps'] = {f'{a}-{b}': len(set(frame.loc[frame.clean_split == a, 'lesion_group'].dropna()) & set(frame.loc[frame.clean_split == b, 'lesion_group'].dropna())) for a, b in combinations(SPLITS, 2)}
    frame.to_csv(ROOT / 'outputs/audit/split_manifest.csv', index=False)
    train, val = frame[frame.clean_split == 'train'], frame[frame.clean_split == 'val']
    assert set(train.label) == set(val.label) == set(range(7))
    rng, chosen = np.random.default_rng(cfg['seed']), []
    for c in range(7):
        rows = train[train.label == c]
        ids = sorted(rows.lesion_group.unique()) if reliable else sorted(rows.sample_id.unique())
        chosen.extend(rng.choice(ids, size=max(1, round(len(ids) * cfg['pilot_fraction'])), replace=False))
    pilot = train[train['lesion_group' if reliable else 'sample_id'].isin(chosen)]
    sampling = {'seed': cfg['seed'], 'fraction': cfg['pilot_fraction'],
                'unit': 'corrected lesion group' if reliable else 'image',
                'rule': 'per class round(fraction*n), minimum one; numpy default_rng; sorted IDs; all group images',
                'npz_sha256': report['sha256'], 'config_sha256': sha(ROOT / 'configs/pilot.yaml')}
    for name, df in [('train', pilot), ('val', val)]:
        df = df.sort_values(['official_split', 'original_index']).reset_index(drop=True)
        assert set(df.label) == set(range(7))
        p = ROOT / f'outputs/pilot/pilot_{name}_manifest.csv'
        text = df.to_csv(index=False)
        if p.exists() and p.read_text() != text:
            raise RuntimeError('Existing locked manifest differs; refusing to resample or overwrite.')
        p.write_text(text)
        sampling[f'{name}_manifest_sha256'] = sha(p)
        sampling[f'{name}_counts'] = counts(df, 'clean_split')
    assert not set(pilot.sample_id) & set(val.sample_id)
    if reliable:
        assert all(v == 0 for v in report['clean_group_overlaps'].values())
        assert not set(pilot.lesion_group) & set(val.lesion_group)
    dump(ROOT / 'outputs/pilot/sampling_config.json', sampling)
    dump(ROOT / 'outputs/audit/data_audit_report.json', report)
    (ROOT / 'outputs/audit/data_audit_report.md').write_text(
        '# 数据与病灶划分审计\n\n' + report['analysis_status'] + '\n\n' +
        '官方 224 NPZ，经 MD5 校验；不是将 28 像素放大。未执行任何 test 性能评价。\n\n' +
        '映射通过显式 split/index 合并，未假定 CSV 行顺序。像素去重不等于病灶独立。\n\n' +
        '```json\n' + json.dumps(report, indent=2, ensure_ascii=False) + '\n```\n')
    print(json.dumps({'mapping': report['mapping_verification'], 'sampling': sampling}, ensure_ascii=False), flush=True)
    return report

def manifests():
    config = json.loads((ROOT / 'outputs/pilot/sampling_config.json').read_text())
    result = []
    for s in ['train', 'val']:
        p = ROOT / f'outputs/pilot/pilot_{s}_manifest.csv'
        assert sha(p) == config[f'{s}_manifest_sha256'], 'Manifest hash changed.'
        result.append(pd.read_csv(p))
    assert not set(result[0].sample_id) & set(result[1].sample_id)
    return result
