import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('TORCH_HOME', str(ROOT / '.cache/torch'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
for d in ['outputs/audit', 'outputs/pilot/predictions', 'outputs/pilot/figures',
          'checkpoints/pilot', 'data/metadata', '.cache']:
    (ROOT / d).mkdir(parents=True, exist_ok=True)

def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n')

def sha(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def command(args):
    p = subprocess.run(args, capture_output=True, text=True)
    return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}

def seed_all(seed=0):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # No claim of bitwise deterministic MPS execution across versions.

def sync(device):
    if str(device) == 'mps':
        import torch
        torch.mps.synchronize()

class Monitor:
    """Sample RSS/system memory/swap every second; MPS peaks sampled by training loop."""
    def __init__(self):
        self.rows = []
        self.stop = threading.Event()
    def sample(self):
        import psutil
        m = psutil.virtual_memory()
        try:
            swap = psutil.swap_memory().used
        except (OSError, PermissionError):
            swap = None
        self.rows.append({'time': time.time(), 'rss_bytes': psutil.Process().memory_info().rss,
                          'system_used_bytes': m.used, 'system_available_bytes': m.available,
                          'swap_used_bytes': swap})
    def loop(self):
        while not self.stop.wait(1):
            self.sample()
    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self
    def __exit__(self, *args):
        self.sample()
        self.stop.set()
        self.thread.join()
    def summary(self):
        return {f'peak_sampled_{k}': max((r[k] for r in self.rows if r[k] is not None), default=None) for k in
                ['rss_bytes', 'system_used_bytes', 'swap_used_bytes']} | {
                    'minimum_sampled_available_bytes': min(r['system_available_bytes'] for r in self.rows),
                    'memory_sampling_interval_s': 1}

def upsert_csv(path, frame, keys):
    import pandas as pd
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[~old[keys].apply(tuple, axis=1).isin(frame[keys].apply(tuple, axis=1))]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False)
