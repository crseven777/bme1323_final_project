#!/usr/bin/env python3
"""Build a portable Ubuntu bundle, verify a received bundle, or pack results."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from src.common import ROOT,sha

def project_files():
    paths = set()
    for name in ['src','configs','scripts','tests','outputs/audit','outputs/pilot','outputs/acceptance_gemini','outputs/acceptance_gemini_v2','outputs/code_checks']:
        for p in (ROOT/name).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts:
                paths.add(p)
    paths.update(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.txt','.yml'])
    for p in (ROOT/'outputs/main').iterdir():
        if p.is_file() and p.suffix in ['.json','.csv','.md']:
            paths.add(p)
    for name in ['predictions','preflight','figures']:
        paths.update(p for p in (ROOT/f'outputs/main/{name}').rglob('*') if p.is_file())
    paths.update(p for p in (ROOT/'outputs/robustness').glob('*') if p.is_file() and p.suffix in ['.json','.csv'])
    paths.update(p for p in (ROOT/'checkpoints/main').glob('PCA_LogReg*.joblib'))
    audit = json.loads((ROOT/'outputs/audit/data_audit_report.json').read_text())
    paths.update(ROOT/p for p in audit['metadata_sha256'])
    return paths

def build(path,with_data,with_weights):
    paths = project_files()
    if with_data:
        paths.add(ROOT/'data/dermamnist_224.npz')
    if with_weights:
        inventory = json.loads((ROOT/'outputs/audit/pretrained_weights.json').read_text())['files']
        paths.update(ROOT/rel for rel in inventory if '/snapshots/' in rel)
    # Include the original sources referenced by saved artifact identities, no environments or unrelated datasets.
    manifest = {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
    path.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path,'w:gz',dereference=True) as tar:
        for p in sorted(paths):
            tar.add(p,arcname=f'dermamnist_benchmark/{p.relative_to(ROOT)}',recursive=False)
        content = json.dumps({'format':1,'sha256':manifest,'data_included':with_data,'weights_included':with_weights},indent=2).encode()
        info = tarfile.TarInfo('dermamnist_benchmark/PACKAGE_CONTENTS.json')
        info.size = len(content)
        tar.addfile(info,io.BytesIO(content))
    print(json.dumps({'archive':str(path),'sha256':sha(path),'bytes':path.stat().st_size,'files':len(paths)},indent=2))

def verify():
    record = json.loads((ROOT/'PACKAGE_CONTENTS.json').read_text())
    bad = [p for p,h in record['sha256'].items() if not (ROOT/p).is_file() or sha(ROOT/p) != h]
    if bad:
        raise RuntimeError(f'Bundle checksum mismatch: {bad}')
    print(f'All {len(record["sha256"])} bundled files verified. No training started.')

def results(path,include_checkpoints):
    paths = {p for name in ['outputs/main','outputs/robustness','outputs/platform/ubuntu']
             for p in (ROOT/name).rglob('*') if p.is_file() and p.suffix not in ['.tmp','.lock']}
    if include_checkpoints:
        paths.update(p for name in ['checkpoints/main','checkpoints/robustness'] for p in (ROOT/name).rglob('*') if p.is_file() and p.suffix in ['.pt','.joblib'])
    path.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(path,'w:gz',dereference=True) as tar:
        for p in sorted(paths):
            tar.add(p,arcname=f'dermamnist_benchmark/{p.relative_to(ROOT)}',recursive=False)
    print(json.dumps({'result_archive':str(path),'sha256':sha(path),'files':len(paths)},indent=2))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action',required=True)
    p = subs.add_parser('build'); p.add_argument('--output',type=Path,default=ROOT/'dist/dermamnist_ubuntu.tar.gz')
    p.add_argument('--with-data',action='store_true'); p.add_argument('--with-weights',action='store_true')
    subs.add_parser('verify')
    p = subs.add_parser('results'); p.add_argument('--output',type=Path,default=ROOT/'dist/dermamnist_results.tar.gz')
    p.add_argument('--include-checkpoints',action='store_true')
    args = parser.parse_args()
    if args.action == 'build':
        build(args.output,args.with_data,args.with_weights)
    elif args.action == 'verify':
        verify()
    else:
        results(args.output,args.include_checkpoints)

if __name__ == '__main__':
    main()
