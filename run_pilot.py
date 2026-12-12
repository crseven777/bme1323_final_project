#!/usr/bin/env python3
"""Reproducible single-seed development pilot. No test-evaluation command."""
import argparse
import gc
import json
import time
import traceback
import yaml
from src.common import ROOT, dump, sha

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['environment', 'prefetch', 'audit', 'pca', 'smoke', 'train', 'report', 'all', 'check'])
    parser.add_argument('--model', choices=['ResNet18', 'DeiT-Tiny', 'Swin-T'])
    parser.add_argument('--tag', default='current')
    parser.add_argument('--cpu-smoke', action='store_true', help='Allow only bounded smoke checks on CPU')
    parser.add_argument('--microbatch', type=int, help='Explicit OOM adjustment; logged separately')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / 'configs/pilot.yaml').read_text())
    try:
        if args.action == 'environment':
            from src.environment import diagnose
            diagnose(args.tag)
        if args.action == 'prefetch':
            from src.train import make_model
            rows = []
            for name in cfg['models']:
                start = time.perf_counter()
                m = make_model(name, cfg)
                rows.append({'name': name, 'model_id': cfg['models'][name]['id'],
                    'download_load_seconds': time.perf_counter()-start, 'pretrained_config': m.pretrained_cfg,
                    'total_parameters_7class': sum(p.numel() for p in m.parameters())})
                del m
                gc.collect()
                print('prefetched', name, rows[-1]['download_load_seconds'], flush=True)
            dump(ROOT / 'outputs/audit/pretrained_weights.json', {'models': rows, 'files': {
                str(p.relative_to(ROOT)): sha(p) for p in (ROOT / '.cache').rglob('*')
                if p.is_file() and (p.suffix in ['.safetensors', '.pth', '.bin'] or '/blobs/' in str(p))}})
        if args.action in ['audit', 'all']:
            from src.data import audit
            audit(cfg)
        if args.action in ['pca', 'all']:
            from src.train import pca_baseline
            pca_baseline(cfg)
        if args.action in ['smoke', 'train', 'all']:
            from src.train import smoke, train_deep
            names = [args.model] if args.model else list(cfg['models'])
            for name in names:
                if args.action in ['smoke', 'all']:
                    smoke(name, cfg, args.cpu_smoke)
                if args.action in ['train', 'all']:
                    smoke_file = ROOT / f'outputs/pilot/{name}_smoke.json'
                    if not smoke_file.exists():
                        smoke(name, cfg)
                    train_deep(name, cfg, args.microbatch)
        if args.action in ['check', 'all']:
            from src.checks import check
            check()
        if args.action in ['report', 'all']:
            from src.report import report
            report()
    except Exception as e:
        failure = {'action': args.action, 'model': args.model, 'microbatch_override': args.microbatch,
                   'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'error': repr(e), 'traceback': traceback.format_exc()}
        with (ROOT / 'outputs/audit/failures.jsonl').open('a') as f:
            f.write(json.dumps(failure, ensure_ascii=False) + '\n')
        raise

if __name__ == '__main__':
    main()
