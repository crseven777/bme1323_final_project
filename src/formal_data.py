"""Portable data/cache preparation, pinned weights, and split-restricted loaders."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms as T
from .common import ROOT, sha
from .formal_runtime import MAIN, atomic_json, configuration, manifest, profile, protocol, read
from .metrics import LABELS, calculate

def prepare_data(download=False):
    lock = protocol()
    source = ROOT/'data/dermamnist_224.npz'
    if not source.exists():
        if not download:
            raise FileNotFoundError('Transfer data/dermamnist_224.npz or run prepare-data --download.')
        audit = read(ROOT/'outputs/audit/data_audit_report.json')
        source.parent.mkdir(parents=True, exist_ok=True)
        tmp = source.with_suffix('.download')
        urllib.request.urlretrieve(audit['source'],tmp)
        if sha(tmp) != lock['source_npz_sha256']:
            raise RuntimeError('Downloaded dataset SHA256 mismatch.')
        os.replace(tmp,source)
    if sha(source) != lock['source_npz_sha256']:
        raise RuntimeError('Official 224 NPZ SHA256 mismatch.')
    full = pd.read_csv(ROOT/'outputs/audit/split_manifest.csv')
    files = {}
    with np.load(source) as z:
        for split in ['train','val','test']:
            images, labels = z[f'{split}_images'],z[f'{split}_labels'].ravel()
            if images.dtype != np.uint8 or images.shape[1:] != (224,224,3):
                raise RuntimeError('Expected native official 224 uint8 arrays.')
            rows = full[full.official_split == split].sort_values('original_index')
            if not np.array_equal(rows.original_index,np.arange(len(images))) or not np.array_equal(rows.label,labels):
                raise RuntimeError('NPZ index/label mismatch.')
            hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in images]
            if hashes != rows.pixel_sha256.tolist():
                raise RuntimeError('Per-image pixel digest mismatch.')
            path = ROOT/f'data/{split}_images.npy'
            if path.exists():
                cached = np.load(path,mmap_mode='r')
                if cached.shape != images.shape or cached.dtype != np.uint8 or not np.array_equal(cached,images):
                    raise RuntimeError(f'Existing pixel cache is incorrect: {path}')
                del cached
            else:
                temp = path.with_name(path.name+'.tmp')
                with temp.open('wb') as f:
                    np.save(f,images)
                os.replace(temp,path)
            files[str(path.relative_to(ROOT))] = sha(path)
    data = {'protocol_sha256':sha(MAIN/'protocol_lock.json'), 'npz_sha256':lock['source_npz_sha256'],
            'array_sha256':files, 'scope':'Raw pixels, labels and grouping integrity only; no test inference.'}
    atomic_json(ROOT/'outputs/platform/ubuntu/data_ready.json',data)
    return data

def require_data():
    protocol()
    path = ROOT/'outputs/platform/ubuntu/data_ready.json'
    if not path.exists():
        raise RuntimeError('Run prepare-data on the destination computer first.')
    record = read(path)
    if record['protocol_sha256'] != sha(MAIN/'protocol_lock.json'):
        raise RuntimeError('Data preparation lock mismatch.')
    for rel,digest in record['array_sha256'].items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError(f'Pixel cache changed: {rel}')

def arrays():
    return {s:np.load(ROOT/f'data/{s}_images.npy',mmap_mode='r') for s in ['train','val','test']}

def weight_path(model, download=False):
    model_id = configuration()['models'][model]['id']
    revision = read(ROOT/'configs/pretrained_revisions.json')[model_id]
    inventory = read(ROOT/'outputs/audit/pretrained_weights.json')['files']
    suffix = f'models--timm--{model_id}/snapshots/{revision}/model.safetensors'
    matches = [(rel,digest) for rel,digest in inventory.items() if rel.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError('Cannot uniquely identify the locked pretrained file.')
    rel,expected = matches[0]
    path = ROOT/rel
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'Run prepare-weights first; missing {rel}')
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo_id=f'timm/{model_id}',revision=revision,
            filename='model.safetensors',cache_dir=ROOT/'.cache/huggingface/hub'))
    if sha(path) != expected:
        raise RuntimeError(f'Pinned pretrained SHA256 mismatch: {model}')
    return path

def make_model(model, pretrained=True):
    import timm
    model_id = configuration()['models'][model]['id']
    overlay = {'file':str(weight_path(model))} if pretrained else {}
    return timm.create_model(model_id,pretrained=pretrained,num_classes=7,pretrained_cfg_overlay=overlay)

class Images(torch.utils.data.Dataset):
    def __init__(self, frame, train=False):
        self.frame = frame.reset_index(drop=True)
        self.arrays = arrays()
        cfg = configuration()
        steps = [T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR)]
        if train:
            steps += [T.RandomHorizontalFlip(),T.RandomVerticalFlip(),
                      T.RandomRotation(cfg['rotation_degrees'],interpolation=T.InterpolationMode.BILINEAR)]
        self.transform = T.Compose(steps+[T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])
    def __len__(self):
        return len(self.frame)
    def __getitem__(self,index):
        row = self.frame.iloc[index]
        return self.transform(Image.fromarray(self.arrays[row.official_split][int(row.original_index)])),int(row.label)

def loader(frame,micro,seed,train=False,device=None):
    return torch.utils.data.DataLoader(Images(frame,train),batch_size=micro,shuffle=train,num_workers=0,
        generator=torch.Generator().manual_seed(seed),drop_last=False,
        pin_memory=bool(profile()['pin_memory'] and device is not None and device.type == 'cuda'))

def prediction_frames(frame,prob):
    calculate(frame.label.values,prob)  # shape, finiteness and probability validation
    if frame.groupby('lesion_group').label.nunique().max() != 1:
        raise RuntimeError('Group labels disagree.')
    image = frame.copy()
    for c in LABELS:
        image[f'p{c}'] = prob[:,c]
    image['prediction'] = prob.argmax(1)
    lesion = image.groupby('lesion_group',sort=True).agg({**{f'p{c}':'mean' for c in LABELS},'label':'first'}).reset_index()
    lesion['prediction'] = lesion[[f'p{c}' for c in LABELS]].values.argmax(1)
    return {'image':image,'lesion':lesion}

def write_predictions(out,frame,prob,model,seed,budget,split):
    out.mkdir(parents=True,exist_ok=True)
    metrics,classes = [],[]
    for unit,f in prediction_frames(frame,prob).items():
        f.to_csv(out/f'{split}_{unit}.csv',index=False)
        m,c,cm = calculate(f.label.values,f[[f'p{i}' for i in LABELS]].values)
        details = {'model':model,'seed':seed,'budget':budget,'split':split,'unit':unit}
        m.update(details)
        for k,v in details.items():
            c[k] = v
        atomic_json(out/f'{split}_{unit}_confusion.json',cm.tolist())
        metrics.append(m)
        classes.append(c)
    pd.DataFrame(metrics).to_csv(out/f'{split}_metrics.csv',index=False)
    pd.concat(classes,ignore_index=True).to_csv(out/f'{split}_class_metrics.csv',index=False)
    return metrics
