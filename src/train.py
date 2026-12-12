import gc
import json
import math
import random
import time
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .common import ROOT, Monitor, dump, seed_all, sha, sync, upsert_csv
from .data import images_for, load_images, manifests
from .metrics import evaluate, selection_score

OUT = ROOT / 'outputs/pilot'

def pca_baseline(cfg):
    train, val = manifests()
    arrays = load_images()
    def flatten(frame):
        return np.stack([np.asarray(Image.fromarray(arrays[r.official_split][r.original_index]).resize(
            (64, 64), Image.Resampling.BILINEAR), dtype=np.float32).ravel() / 255 for r in frame.itertuples()])
    start = time.perf_counter()
    with Monitor() as mon, threadpool_limits(limits=4):
        x, xv = flatten(train), flatten(val)
        pca = PCA(n_components=max(cfg['pca_dimensions']), svd_solver='randomized', random_state=cfg['seed'])
        pca.fit(x)
        z = pca.transform(x)
        zv = pca.transform(xv)
        weights = len(train) / (7 * np.bincount(train.label, minlength=7))
        best, rows = None, []
        for d in sorted(cfg['pca_dimensions']):
            scaler = StandardScaler().fit(z[:, :d])
            a, b = scaler.transform(z[:, :d]), scaler.transform(zv[:, :d])
            for c in sorted(cfg['logistic_C']):
                tic = time.perf_counter()
                model = LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=3000,
                    class_weight=dict(enumerate(weights)), random_state=cfg['seed'], tol=1e-5)
                model.fit(a, train.label.values)
                prob = model.predict_proba(b)
                score = selection_score(val, prob)
                rows.append({'dimension': d, 'C': c, 'validation_macro_f1': score,
                             'fit_predict_s': time.perf_counter() - tic, 'n_iter': int(model.n_iter_.max())})
                # Sorted loop + strict improvement implements dimension/C tie-break.
                if best is None or score > best[0]:
                    best = (score, d, c, scaler, model, prob)
        elapsed = time.perf_counter() - start
    pd.DataFrame(rows).to_csv(OUT / 'pca_search.csv', index=False)
    score, d, c, scaler, model, prob = best
    joblib.dump({'pca': pca, 'dimension': d, 'scaler': scaler, 'classifier': model,
                 'config': cfg, 'sampling': json.loads((OUT / 'sampling_config.json').read_text())},
                ROOT / 'checkpoints/pilot/PCA_LogReg.joblib')
    restored = joblib.load(ROOT / 'checkpoints/pilot/PCA_LogReg.joblib')
    restored_prob = restored['classifier'].predict_proba(restored['scaler'].transform(restored['pca'].transform(xv)[:, :d]))
    assert np.allclose(restored_prob, prob, atol=1e-6)
    evaluate('PCA_LogReg', val, prob)
    dump(OUT / 'pca_selected.json', {'dimension': d, 'C': c, 'macro_f1': score,
         'pca_fitted_rows': len(train), 'scaler_fitted_rows': len(train), 'classifier_fitted_rows': len(train),
         'checkpoint_sha256': sha(ROOT / 'checkpoints/pilot/PCA_LogReg.joblib'), 'restore_passed': True})
    runtime = {'model': 'PCA_LogReg', 'device': 'cpu', 'training_wall_s': elapsed,
        'timing_scope': '64px preprocessing, shared PCA, all 9 candidate fits and validation; excludes NPZ loading/download',
        'total_parameters': int(pca.components_.size + pca.mean_.size + scaler.mean_.size * 2 + model.coef_.size + model.intercept_.size),
        'trainable_parameters_head': None, 'trainable_parameters_finetune': None,
        'microbatch': None, 'gradient_accumulation': None, **mon.summary(),
        'mps_current_allocated_peak_bytes': None, 'mps_driver_allocated_peak_bytes': None}
    upsert_csv(OUT / 'runtime_summary.csv', pd.DataFrame([runtime]), ['model'])
    pd.DataFrame(mon.rows).to_csv(OUT / 'PCA_LogReg_memory_samples.csv', index=False)
    print('PCA_LogReg', best[:3], 'wall_s', elapsed, flush=True)

def make_model(name, cfg, pretrained=True):
    import timm
    model_id = cfg['models'][name]['id']
    revisions_path = ROOT / 'configs/pretrained_revisions.json'
    revisions = json.loads(revisions_path.read_text()) if revisions_path.exists() else {}
    overlay = {'hf_hub_id': f'timm/{model_id}@{revisions[model_id]}'} if model_id in revisions else {}
    return timm.create_model(model_id, pretrained=pretrained, num_classes=7,
                             pretrained_cfg_overlay=overlay)

def head_parameters(model):
    return list(model.get_classifier().parameters())

def stage_model(model, stage):
    import torch
    if stage == 'head':
        for p in model.parameters():
            p.requires_grad_(False)
        for p in head_parameters(model):
            p.requires_grad_(True)
        model.eval()
        model.get_classifier().train()
    else:
        model.requires_grad_(True)
        model.train()
        # Fix ResNet BN running mean/variance; affine parameters remain trainable.
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

def optimizer_for(model, stage, cfg):
    import torch
    heads = head_parameters(model)
    ids = {id(p) for p in heads}
    groups = [{'params': heads, 'lr': cfg['head_lr']}] if stage == 'head' else [
        {'params': [p for p in model.parameters() if id(p) not in ids], 'lr': cfg['backbone_lr']},
        {'params': heads, 'lr': cfg['finetune_head_lr']}]
    return torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])

class Dataset:
    def __init__(self, frame, arrays, cfg, train):
        from torchvision import transforms as T
        self.frame, self.arrays = frame, arrays
        steps = [T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)]
        if train:
            steps += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(cfg['rotation_degrees'], interpolation=T.InterpolationMode.BILINEAR)]
        self.transform = T.Compose(steps + [T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        return self.transform(Image.fromarray(self.arrays[row.official_split][int(row.original_index)])), int(row.label)

def loaders(cfg, micro):
    import torch
    train, val = manifests()
    arrays = load_images()
    g = torch.Generator().manual_seed(cfg['seed'])
    return (torch.utils.data.DataLoader(Dataset(train, arrays, cfg, True), batch_size=micro,
            shuffle=True, num_workers=0, generator=g),
            torch.utils.data.DataLoader(Dataset(val, arrays, cfg, False), batch_size=micro,
            shuffle=False, num_workers=0), train, val)

def train_epoch(model, loader, opt, weights, device, accumulation, max_batches=None, verify_grad=False):
    """Normalize by sum of target weights in EACH actual accumulation window.

    This gives exact weighted CE over the effective batch, including the last
    incomplete window. No division by a nominal number of accumulation steps.
    """
    import torch
    opt.zero_grad(set_to_none=True)
    total, denominator, batches, updates = 0., 0., 0, 0
    mps_current, mps_driver = 0, 0
    window = []
    def update(window):
        nonlocal total, denominator, updates, mps_current, mps_driver
        norm = sum(float(weights[y.to(device)].sum().item()) for _, y in window)
        for x, y in window:
            x, y = x.to(device), y.to(device)
            output = model(x)
            assert output.shape == (len(y), 7)
            loss = torch.nn.functional.cross_entropy(output, y, weight=weights, reduction='sum')
            assert torch.isfinite(loss).item()
            (loss / norm).backward()
            total += float(loss.detach().item())
            if device == 'mps':
                mps_current = max(mps_current, torch.mps.current_allocated_memory())
                mps_driver = max(mps_driver, torch.mps.driver_allocated_memory())
        if verify_grad:
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert grads and all(torch.isfinite(g).all().item() for g in grads)
            assert any(torch.count_nonzero(g).item() for g in grads)
        opt.step()
        opt.zero_grad(set_to_none=True)
        denominator += norm
        updates += 1
    for batch in loader:
        if max_batches is not None and batches >= max_batches:
            break
        window.append(batch)
        batches += 1
        if len(window) == accumulation:
            update(window)
            window = []
    if window:
        update(window)
    return {'train_loss': total / denominator, 'batches': batches, 'optimizer_updates': updates,
            'mps_current_allocated_peak_bytes': mps_current if device == 'mps' else None,
            'mps_driver_allocated_peak_bytes': mps_driver if device == 'mps' else None}

def validate(model, loader, weights, device):
    import torch
    model.eval()
    probs, loss, denominator = [], 0., 0.
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss += torch.nn.functional.cross_entropy(logits, y, weight=weights, reduction='sum').item()
            denominator += weights[y].sum().item()
            probs.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(probs), loss / denominator

def choose_device(cpu_smoke=False):
    import torch
    if torch.backends.mps.is_available():
        return 'mps'
    if cpu_smoke:
        return 'cpu'
    raise RuntimeError('MPS unavailable in this process. Full CPU training disabled. Run in ordinary terminal or approved unsandboxed process.')

def smoke(name, cfg, cpu_smoke=False):
    import torch
    seed_all(cfg['seed'])
    device = choose_device(cpu_smoke)
    micro = cfg['models'][name]['microbatch'] if device == 'mps' else 2
    dl, _, train, _ = loaders(cfg, micro)
    tic = time.perf_counter()
    model = make_model(name, cfg).to(device)
    load_s = time.perf_counter() - tic
    weights = torch.tensor(len(train) / (7 * np.bincount(train.label, minlength=7)), dtype=torch.float32, device=device)
    result = {'model': name, 'model_id': cfg['models'][name]['id'], 'device': device,
              'microbatch': micro, 'load_download_s': load_s, 'input_shape': [micro, 3, 224, 224],
              'output_shape': [micro, 7], 'total_parameters': sum(p.numel() for p in model.parameters()),
              'pretrained_config': model.pretrained_cfg, 'stages': []}
    with Monitor() as mon:
        for stage in ['head', 'finetune']:
            stage_model(model, stage)
            opt = optimizer_for(model, stage, cfg)
            head = head_parameters(model)[0]
            backbone = next(p for p in model.parameters() if id(p) not in {id(v) for v in head_parameters(model)})
            before_h, before_b = head.detach().cpu().clone(), backbone.detach().cpu().clone()
            sync(device)
            start = time.perf_counter()
            r = train_epoch(model, dl, opt, weights, device, 2, max_batches=2, verify_grad=True)
            sync(device)
            r.update(stage=stage, seconds=time.perf_counter()-start,
                     head_updated=not torch.equal(before_h, head.detach().cpu()),
                     backbone_updated=not torch.equal(before_b, backbone.detach().cpu()),
                     trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            assert r['head_updated'] and (r['backbone_updated'] if stage == 'finetune' else not r['backbone_updated'])
            result['stages'].append(r)
            print('smoke', name, r, flush=True)
        model.eval()
        x, _ = next(iter(dl))
        with torch.no_grad():
            before = model(x.to(device)).cpu()
        p = ROOT / f'checkpoints/pilot/{name}_smoke.pt'
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict()}, p)
        model.load_state_dict(torch.load(p, map_location=device, weights_only=False)['model'])
        with torch.no_grad():
            after = model(x.to(device)).cpu()
        assert torch.allclose(before, after, atol=1e-6)
        result.update(checkpoint_restore_passed=True, checkpoint_sha256=sha(p))
    result.update(mon.summary())
    dump(OUT / f'{name}_smoke.json', result)
    del model, opt, x, before, after
    gc.collect()
    if device == 'mps':
        torch.mps.empty_cache()
    return result

def train_deep(name, cfg, micro_override=None, resume=True):
    import torch
    seed_all(cfg['seed'])
    device = choose_device()
    micro = micro_override or cfg['models'][name]['microbatch']
    accumulation = math.ceil(cfg['effective_batch'] / micro)
    dl, vl, train, val = loaders(cfg, micro)
    tic = time.perf_counter()
    model = make_model(name, cfg).to(device)
    sync(device)
    load_s = time.perf_counter() - tic
    best_path, last_path = [ROOT / f'checkpoints/pilot/{name}_{s}.pt' for s in ['best', 'last']]
    sampling = json.loads((OUT / 'sampling_config.json').read_text())
    weights = torch.tensor(len(train) / (7 * np.bincount(train.label, minlength=7)), dtype=torch.float32, device=device)
    dump(OUT / f'{name}_model.json', {'model_id': cfg['models'][name]['id'], 'pretrained_config': model.pretrained_cfg,
         'total_parameters': sum(p.numel() for p in model.parameters()), 'class_weights': weights.cpu().tolist(),
         'bn_running_statistics': 'fixed; affine trainable during finetune',
         'preprocessing_deviation': 'Unified direct bilinear resize 224 with no center crop; rotations +/-15 degrees; ImageNet mean/std shared.',
         'precision': 'float32', 'scheduler': 'constant LR within each stage in this fixed 2+3 pilot'})
    history, best, start_epoch, elapsed_prior, prior_state = [], -1., 1, 0., None
    if resume and last_path.exists():
        prior_state = torch.load(last_path, map_location='cpu', weights_only=False)
        assert prior_state['config'] == cfg and prior_state['sampling'] == sampling
        assert prior_state['microbatch'] == micro
        model.load_state_dict(prior_state['model'])
        history, best = prior_state['history'], prior_state['best_score']
        start_epoch = prior_state['epoch'] + 1
        elapsed_prior = prior_state['training_wall_s']
        torch.set_rng_state(prior_state['torch_rng'])
        torch.mps.set_rng_state(prior_state['mps_rng'])
        np.random.set_state(prior_state['numpy_rng'])
        random.setstate(prior_state['python_rng'])
        dl.generator.set_state(prior_state['loader_rng'])
    opt, previous_stage, state = None, None, None
    sync(device)
    start = time.perf_counter()
    with Monitor() as mon:
        for epoch in range(start_epoch, cfg['head_epochs'] + cfg['finetune_epochs'] + 1):
            stage = 'head' if epoch <= cfg['head_epochs'] else 'finetune'
            stage_model(model, stage)
            if stage != previous_stage:
                opt = optimizer_for(model, stage, cfg)
                if prior_state is not None and prior_state['stage'] == stage:
                    opt.load_state_dict(prior_state['optimizer'])
                previous_stage = stage
            sync(device)
            tic = time.perf_counter()
            r = train_epoch(model, dl, opt, weights, device, accumulation)
            sync(device)
            r['train_s'] = time.perf_counter() - tic
            tic = time.perf_counter()
            prob, val_loss = validate(model, vl, weights, device)
            sync(device)
            r['val_s'] = time.perf_counter() - tic
            score = selection_score(val, prob)
            r.update(model=name, epoch=epoch, stage=stage, val_loss=val_loss, val_macro_f1=score,
                     trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     microbatch=micro, gradient_accumulation=accumulation, device=device)
            improved = score > best
            best = max(best, score)
            history.append(r)
            state = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'config': cfg,
                'sampling': sampling, 'history': history, 'epoch': epoch, 'stage': stage, 'best_score': best,
                'microbatch': micro, 'training_wall_s': elapsed_prior + time.perf_counter()-start,
                'torch_rng': torch.get_rng_state(), 'mps_rng': torch.mps.get_rng_state(),
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'loader_rng': dl.generator.get_state()}
            torch.save(state, last_path)
            if improved:
                torch.save(state, best_path)
            upsert_csv(OUT / 'training_history.csv', pd.DataFrame(history), ['model', 'epoch'])
            print(name, epoch, stage, 'loss', r['train_loss'], 'val_f1', score,
                  'train_s', r['train_s'], 'val_s', r['val_s'], flush=True)
        sync(device)
        wall = elapsed_prior + time.perf_counter()-start
        saved = torch.load(best_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        prob, _ = validate(model, vl, weights, device)
        assert abs(selection_score(val, prob) - best) < 1e-10, 'Best checkpoint score failed to reproduce.'
        evaluate(name, val, prob)
    pd.DataFrame(mon.rows).to_csv(OUT / f'{name}_memory_samples.csv', index=False)
    runtime = {'model': name, 'device': device, 'load_download_s': load_s,
        'training_wall_s': wall, 'timing_scope': '5 complete train/validation epochs and checkpoint writes; excludes pretrained download/load and smoke; resume excludes interruption',
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters_head': sum(p.numel() for p in head_parameters(model)),
        'trainable_parameters_finetune': sum(p.numel() for p in model.parameters()),
        'microbatch': micro, 'gradient_accumulation': accumulation, 'effective_batch': micro*accumulation,
        'best_epoch': saved['epoch'], 'completed_epochs': len(history),
        **mon.summary(), 'mps_current_allocated_peak_bytes': max(h['mps_current_allocated_peak_bytes'] for h in history),
        'mps_driver_allocated_peak_bytes': max(h['mps_driver_allocated_peak_bytes'] for h in history)}
    upsert_csv(OUT / 'runtime_summary.csv', pd.DataFrame([runtime]), ['model'])
    dump(OUT / f'{name}_checkpoint.json', {'best_sha256': sha(best_path), 'last_sha256': sha(last_path),
         'best_epoch': saved['epoch'], 'restore_score_passed': True})
    del model, opt, saved, state, prior_state
    gc.collect()
    torch.mps.empty_cache()
    return runtime
