"""Portable formal-experiment I/O, integrity, execution profiles and CUDA diagnostics."""
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import warnings
import numpy as np
import pandas as pd
import yaml
from .common import ROOT, sha

MAIN = ROOT / 'outputs/main'
MODELS = ['ResNet18', 'DeiT-Tiny', 'Swin-T']
STAGES = ['PCA_LogReg', *MODELS, 'ResNet18_50pct', 'DeiT-Tiny_50pct', 'test_statistics']

def read(path):
    return json.loads(Path(path).read_text())

def _json(value):
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return value

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(_json(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)

def atomic_torch(path, value):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def freeze_json(path, value):
    value = _json(value)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Immutable lock mismatch: {path}. Do not overwrite or mix runs.')
    else:
        atomic_json(path, value)

def configuration():
    return yaml.safe_load((ROOT/'configs/main.yaml').read_text())

def profile():
    return yaml.safe_load((ROOT/'configs/ubuntu.yaml').read_text())

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')

def platform_output():
    """Keep Mac development diagnostics separate from Ubuntu runtime evidence."""
    return ROOT/('outputs/platform/ubuntu' if platform.system() == 'Linux' else f'outputs/platform/{platform.system().lower()}')

def protocol():
    lock = read(MAIN/'protocol_lock.json')
    for file, expected in [('configs/main.yaml', lock['config_sha256']),
                           ('requirements-lock.txt', lock['requirements_sha256']),
                           ('outputs/audit/data_audit_report.json', lock['audit_report_sha256']),
                           ('outputs/audit/split_manifest.csv', lock['source_split_manifest_sha256']),
                           ('outputs/audit/pretrained_weights.json', lock['pretrained_weight_inventory_sha256'])]:
        if sha(ROOT/file) != expected:
            raise RuntimeError(f'Protocol source changed: {file}')
    if read(ROOT/'configs/pretrained_revisions.json') != lock['pretrained_revisions']:
        raise RuntimeError('Pretrained revision lock changed.')
    for split, digest in lock['manifest_sha256'].items():
        if sha(MAIN/f'{split}_manifest.csv') != digest:
            raise RuntimeError(f'Locked {split} manifest changed.')
    frames = {s: pd.read_csv(MAIN/f'{s}_manifest.csv') for s in ['train', 'val', 'test']}
    for s, f in frames.items():
        if not f.sample_id.is_unique or f.lesion_group.isna().any() or set(f.label) != set(range(7)):
            raise RuntimeError(f'Invalid manifest {s}')
        if f.groupby('lesion_group').label.nunique().max() != 1:
            raise RuntimeError('Within-group label conflict.')
    for a, b in [('train','val'),('train','test'),('val','test')]:
        if set(frames[a].sample_id)&set(frames[b].sample_id) or set(frames[a].lesion_group)&set(frames[b].lesion_group):
            raise RuntimeError(f'Split overlap {a}/{b}')
    return lock

def manifest(split, budget='full'):
    lock = protocol()
    if split == 'train' and budget == 'half':
        p = ROOT/'outputs/robustness/train_50pct_manifest.csv'
        sublock = read(ROOT/'outputs/robustness/sampling_lock.json')
        if sublock['protocol_sha256'] != sha(MAIN/'protocol_lock.json') or sha(p) != sublock['manifest_sha256']:
            raise RuntimeError('Robustness subset lock mismatch.')
    else:
        p = MAIN/f'{split}_manifest.csv'
    return pd.read_csv(p)

def prepare_subset():
    protocol()
    cfg = configuration()['robustness']
    full = pd.read_csv(MAIN/'train_manifest.csv')
    rng, ids = np.random.default_rng(cfg['seed']), []
    for c in range(7):
        groups = sorted(full.loc[full.label == c, 'lesion_group'].unique())
        ids.extend(rng.choice(groups, max(1, round(len(groups)*cfg['fraction'])), replace=False))
    sub = full[full.lesion_group.isin(ids)].reset_index(drop=True)
    path = ROOT/'outputs/robustness/train_50pct_manifest.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    text = sub.to_csv(index=False)
    if path.exists() and path.read_text() != text:
        raise RuntimeError('Refusing to resample an existing robustness subset.')
    if not path.exists():
        path.write_text(text)
    freeze_json(path.parent/'sampling_lock.json', {'protocol_sha256': sha(MAIN/'protocol_lock.json'),
        'seed': cfg['seed'], 'fraction': cfg['fraction'], 'unit': 'corrected lesion group',
        'rule': 'sorted groups, numpy default_rng, per-class round(n*fraction), retain all images',
        'manifest_sha256': sha(path), 'images': len(sub), 'groups': sub.lesion_group.nunique(),
        'image_class_counts': sub.label.value_counts().sort_index().to_dict(),
        'group_class_counts': sub.drop_duplicates('lesion_group').label.value_counts().sort_index().to_dict()})
    return sub

def stage_name(model, budget):
    return model if budget == 'full' else model+'_50pct'

def run_paths(model, seed, budget='full'):
    root = 'main' if budget == 'full' else 'robustness'
    return ROOT/f'outputs/{root}/runs/{model}/seed{seed}', ROOT/f'checkpoints/{root}/{model}/seed{seed}'

def state_update(stage, status, **details):
    p = MAIN/'stage_status.json'
    state = read(p)
    state['stages'][stage].update(status=status, **details)
    state.update(updated_at=now(), automatic_next_stage=False, background_queue=False)
    atomic_json(p, state)

@contextmanager
def exclusive():
    MAIN.mkdir(parents=True, exist_ok=True)
    with (MAIN/'.execution.lock').open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another experiment command is already running.') from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

def safe_command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return {'returncode':p.returncode, 'stdout':p.stdout.strip(), 'stderr':p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'returncode':None, 'stdout':'', 'stderr':repr(e)}

def cuda_settings():
    p = profile()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', p['cublas_workspace_config'])
    if os.environ['CUBLAS_WORKSPACE_CONFIG'] != p['cublas_workspace_config']:
        raise RuntimeError('CUBLAS_WORKSPACE_CONFIG differs from the execution profile.')
    import torch
    torch.set_float32_matmul_precision(p['matmul_precision'])
    torch.backends.cuda.matmul.allow_tf32 = p['tf32']
    torch.backends.cudnn.allow_tf32 = p['tf32']
    torch.backends.cudnn.benchmark = p['cudnn_benchmark']
    torch.backends.cudnn.deterministic = p['deterministic_algorithms']
    torch.use_deterministic_algorithms(p['deterministic_algorithms'])

def cuda_device():
    cuda_settings()
    import torch
    p = profile()
    if p['require_linux_for_formal_training'] and platform.system() != 'Linux':
        raise RuntimeError('Formal deep training/evaluation is restricted to the Ubuntu CUDA computer.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. CPU/MPS fallback is disabled for formal deep execution.')
    d = torch.device('cuda', p['device_index'])
    name = torch.cuda.get_device_name(d)
    if p['expected_device_name_contains'].lower() not in name.lower():
        raise RuntimeError(f'Expected {p["expected_device_name_contains"]}, found {name}. Record a reviewed profile change first.')
    torch.cuda.set_device(d)
    return d

def environment(require_cuda=False):
    cuda_settings()
    import torch
    device = cuda_device() if require_cuda else (torch.device('cuda', profile()['device_index']) if torch.cuda.is_available() else None)
    versions = {p:importlib.metadata.version(p) for p in ['torch','torchvision','timm','medmnist','numpy',
                'scipy','scikit-learn','pandas','pillow','psutil','safetensors','huggingface_hub']}
    data = {'time':now(), 'platform':platform.platform(), 'architecture':platform.machine(),
        'python':sys.version, 'executable':sys.executable, 'versions':versions,
        'torch_cuda_build':torch.version.cuda, 'cuda_available':torch.cuda.is_available(),
        'execution_profile':profile(), 'nvidia_smi':safe_command(['nvidia-smi']),
        'nvidia_driver':safe_command(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']),
        'pip_check':safe_command([sys.executable,'-m','pip','check']), 'device':None, 'cuda_backward':False}
    if device is not None:
        props = torch.cuda.get_device_properties(device)
        x = torch.randn(8,8,device=device,requires_grad=True)
        x.square().mean().backward()
        torch.cuda.synchronize(device)
        data.update(device={'name':props.name, 'index':device.index, 'total_memory_bytes':props.total_memory,
                            'capability':list(torch.cuda.get_device_capability(device))},
                    cuda_backward=bool(torch.isfinite(x.grad).all().item()))
    out = platform_output()
    atomic_json(out/'environment_latest.json',data)
    atomic_json(out/f'environment_{time.time_ns()}.json',data)
    out.mkdir(parents=True, exist_ok=True)
    (out/'requirements-installed.txt').write_text(safe_command([sys.executable,'-m','pip','freeze'])['stdout']+'\n')
    if data['pip_check']['returncode'] != 0:
        raise RuntimeError('Dependency check failed.')
    if require_cuda and not data['cuda_backward']:
        raise RuntimeError('CUDA backward check failed.')
    return data

def code_identity():
    """Training/selection semantics only; reporting and analysis are versioned separately."""
    paths = ['run_main.py','configs/ubuntu.yaml','configs/main.yaml','configs/pretrained_revisions.json',
             'src/formal_runtime.py','src/formal_training.py','src/formal_data.py','src/metrics.py','src/common.py']
    return {p:sha(ROOT/p) for p in paths}

def analysis_code_identity():
    return {p:sha(ROOT/p) for p in ['src/formal_evaluation.py','src/formal_statistics.py','src/metrics.py']}

def verify_analysis_identity(lock):
    if lock.get('analysis_code_sha256') != analysis_code_identity():
        raise RuntimeError('Test/statistics implementation changed after the test lock; review the analysis version before reusing test outputs.')

def observe_environment(out,env,action):
    """Driver versions are provenance, not a reason to discard otherwise compatible runs."""
    path = out/'environment_observations.json'
    observations = read(path) if path.exists() else []
    driver = env.get('nvidia_driver',{}).get('stdout')
    prior = {r.get('driver_version') for r in observations if r.get('driver_version')}
    changed = bool(prior and driver not in prior)
    observations.append({'time':now(),'action':action,'driver_version':driver,
        'driver_changed':changed,'device':env['device'],'cuda_build':env['torch_cuda_build']})
    atomic_json(path,observations)
    if changed:
        warnings.warn('NVIDIA driver changed; recorded in environment_observations.json. Reproducibility across driver versions is not guaranteed.',RuntimeWarning)
    return observations

def execution_identity(model, seed, budget, microbatch, env):
    lock = protocol()
    return {'identity_schema':2,'protocol_sha256':sha(MAIN/'protocol_lock.json'), 'code_sha256':code_identity(),
        'model':model, 'seed':seed, 'budget':budget, 'microbatch':microbatch,
        'effective_batch':configuration()['effective_batch'], 'profile':profile(),
        'train_sha256':sha(ROOT/'outputs/robustness/train_50pct_manifest.csv') if budget == 'half' else lock['manifest_sha256']['train'],
        'val_sha256':lock['manifest_sha256']['val'], 'versions':env['versions'],
        'cuda_build':env['torch_cuda_build'], 'device':env['device'], 'python_major_minor':list(sys.version_info[:2])}

def sync(device):
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rng_state(loaders):
    import torch
    return {'python':random.getstate(), 'numpy':np.random.get_state(), 'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loaders':[x.generator.get_state() for x in loaders]}

def restore_rng(state, loaders):
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    for loader, value in zip(loaders,state['loaders']):
        loader.generator.set_state(value)
