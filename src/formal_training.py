"""One CUDA model stage, resumable epochs, cosine LR and fine-stage early stopping."""
import gc
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from .common import ROOT, Monitor, sha
from .formal_runtime import (MAIN, STAGES, atomic_json, atomic_torch, configuration, cuda_device,
    code_identity, execution_identity, freeze_json, manifest, now, observe_environment, profile, protocol, read, restore_rng, rng_state,
    run_paths, seed_all, stage_name, state_update, sync)
from .formal_data import loader, make_model, require_data, write_predictions
from .metrics import selection_score

def head_parameters(model):
    return list(model.get_classifier().parameters())

def set_stage(model,stage):
    if stage == 'head':
        model.requires_grad_(False)
        model.eval()
        model.get_classifier().requires_grad_(True)
        model.get_classifier().train()
    else:
        model.requires_grad_(True)
        model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()

def optimizer(model,stage,cfg):
    head = head_parameters(model)
    ids = {id(p) for p in head}
    groups = [{'params':head,'lr':cfg['head_lr']}] if stage == 'head' else [
        {'params':[p for p in model.parameters() if id(p) not in ids],'lr':cfg['backbone_lr']},
        {'params':head,'lr':cfg['finetune_head_lr']}]
    return torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'],foreach=False)

def learning_objects(model,stage,cfg):
    opt = optimizer(model,stage,cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['finetune_epochs'],eta_min=0.) if stage == 'finetune' else None
    return opt,sched

def update_selection(best,bad,score,fine,patience):
    improved = score > best
    if improved:
        best,bad = score,0
    elif fine:
        bad += 1
    return best,bad,improved,bool(fine and bad >= patience)

def train_epoch(model,dl,opt,weights,device,accumulation,max_batches=None,verify_grad=False):
    total = torch.zeros((),device=device)
    denominator,batches,updates = 0.,0,0
    cpu_weights = weights.detach().cpu()
    window = []
    def step(window):
        nonlocal total,denominator,updates
        norm = float(cpu_weights[torch.cat([y for _,y in window])].sum())
        opt.zero_grad(set_to_none=True)
        for x,y in window:
            x,y = x.to(device),y.to(device)
            logits = model(x)
            if logits.shape != (len(y),7):
                raise RuntimeError(f'Unexpected logits shape: {logits.shape}')
            loss = torch.nn.functional.cross_entropy(logits,y,weight=weights,reduction='sum')
            if not torch.isfinite(loss).item():
                raise RuntimeError('Nonfinite training loss.')
            (loss/norm).backward()
            total += loss.detach()
        if verify_grad:
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            norms = torch.stack([g.detach().norm() for g in grads])
            if not torch.isfinite(norms).all().item() or not (norms > 0).any().item():
                raise RuntimeError('Missing/nonfinite/zero gradients.')
        opt.step()
        opt.zero_grad(set_to_none=True)
        denominator += norm
        updates += 1
    for batch in dl:
        if max_batches is not None and batches >= max_batches:
            break
        window.append(batch)
        batches += 1
        if len(window) == accumulation:
            step(window)
            window = []
    if window:
        step(window)
    if denominator == 0:
        raise RuntimeError('Empty training loader.')
    return {'train_loss':float(total.item())/denominator,'batches':batches,'optimizer_updates':updates}

@torch.no_grad()
def predict(model,dl,weights,device):
    model.eval()
    probabilities,total,denom = [],0.,0.
    for x,y in dl:
        x,y = x.to(device),y.to(device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits,y,weight=weights,reduction='sum')
        if not torch.isfinite(loss).item():
            raise RuntimeError('Nonfinite evaluation loss.')
        total += loss.item()
        denom += weights[y].sum().item()
        probabilities.append(logits.softmax(1).cpu().numpy())
    return np.concatenate(probabilities),total/denom

def verify_result(model,seed,budget='full'):
    out,ck = run_paths(model,seed,budget)
    p = out/'result.json'
    if not p.exists():
        raise RuntimeError(f'Run not complete: {model} seed={seed} budget={budget}')
    result = read(p)
    if result['status'] != 'completed' or result['identity']['protocol_sha256'] != sha(MAIN/'protocol_lock.json'):
        raise RuntimeError('Completed-run identity mismatch.')
    if result['identity']['code_sha256'] != code_identity():
        raise RuntimeError('Formal source changed since this run; review the saved code identity before continuing.')
    for rel,digest in result['artifacts'].items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError(f'Completed artifact changed: {rel}')
    val = manifest('val')
    prediction = pd.read_csv(out/'validation_image.csv')
    if prediction.sample_id.tolist() != val.sample_id.tolist():
        raise RuntimeError('Saved validation order mismatch.')
    score = selection_score(val,prediction[[f'p{i}' for i in range(7)]].values)
    if abs(score-result['best_validation_macro_f1']) > 1e-12:
        raise RuntimeError('Saved score cannot be reproduced.')
    return result

def run_seed(model,seed,budget,micro,env):
    cfg = configuration()
    device = cuda_device()
    seed_all(seed)
    out,ck = run_paths(model,seed,budget)
    out.mkdir(parents=True,exist_ok=True)
    ck.mkdir(parents=True,exist_ok=True)
    identity = execution_identity(model,seed,budget,micro,env)
    freeze_json(out/'execution_lock.json',identity)
    observe_environment(out,env,'verification_only' if (out/'result.json').exists() else ('resume' if (ck/'last.pt').exists() else 'start'))
    if (out/'result.json').exists():
        return verify_result(model,seed,budget)
    train,val = manifest('train',budget),manifest('val')
    dl = loader(train,micro,seed,True,device)
    vl = loader(val,micro,seed+100000,False,device)
    weights = torch.tensor(len(train)/(7*np.bincount(train.label,minlength=7)),dtype=torch.float32,device=device)
    start = time.perf_counter()
    net = make_model(model).to(device)
    sync(device)
    load_s = time.perf_counter()-start
    total_params = sum(p.numel() for p in net.parameters())
    head_params = sum(p.numel() for p in head_parameters(net))
    backbone = next(p for p in net.parameters() if id(p) not in {id(x) for x in head_parameters(net)})
    initial_backbone = backbone.detach().cpu().clone()
    bn_initial = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()
                  if any(t in k for t in ['running_mean','running_var','num_batches_tracked'])}
    last_path,best_path = ck/'last.pt',ck/'best.pt'
    state = torch.load(last_path,map_location='cpu',weights_only=False) if last_path.exists() else None
    history,best,bad,best_epoch,active_prior = [],-1.,0,0,0.
    start_epoch,finished = 1,False
    if state:
        if state['identity'] != identity:
            raise RuntimeError('Resume identity/configuration/hardware mismatch.')
        net.load_state_dict(state['model'])
        history,best,bad,best_epoch = state['history'],state['best'],state['bad_epochs'],state['best_epoch']
        start_epoch,finished = state['epoch']+1,state['finished']
        active_prior = state['active_wall_s']
        if (out/'progress.json').exists():
            progress = read(out/'progress.json')
            if progress['last_checkpoint_sha256'] == sha(last_path):
                active_prior,history = progress['active_wall_s'],progress['history']
    opt,sched,previous_stage,current = None,None,None,None
    cuda_current,cuda_reserved = 0,0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    active_start = time.perf_counter()
    memory_file = out/f'memory_samples_{time.time_ns()}.csv'
    prior_memory = read(out/'resume_memory_summary.json') if (out/'resume_memory_summary.json').exists() else {}
    with Monitor() as mon:
        for epoch in range(start_epoch,cfg['head_epochs']+cfg['finetune_epochs']+1):
            if finished:
                break
            stage = 'head' if epoch <= cfg['head_epochs'] else 'finetune'
            set_stage(net,stage)
            if stage != previous_stage:
                opt,sched = learning_objects(net,stage,cfg)
                if state and state['stage'] == stage:
                    opt.load_state_dict(state['optimizer'])
                    if sched:
                        sched.load_state_dict(state['scheduler'])
                if stage == 'finetune' and not (state and state['stage'] == stage):
                    bad = 0
                previous_stage = stage
            if state is not None:
                restore_rng(state['rng'],[dl,vl])
                state = None
            lrs = [g['lr'] for g in opt.param_groups]
            sync(device)
            t = time.perf_counter()
            row = train_epoch(net,dl,opt,weights,device,cfg['effective_batch']//micro)
            sync(device)
            row['train_s'] = time.perf_counter()-t
            t = time.perf_counter()
            probability,val_loss = predict(net,vl,weights,device)
            sync(device)
            row['val_s'] = time.perf_counter()-t
            score = selection_score(val,probability)
            best,bad,improved,early_stop = update_selection(best,bad,score,stage == 'finetune',cfg['early_stopping']['patience'])
            if improved:
                best_epoch = epoch
            if sched:
                sched.step()  # Epoch j used factor (1+cos(pi*(j-1)/20))/2.
            finished = early_stop or epoch == cfg['head_epochs']+cfg['finetune_epochs']
            row.update(model=model,seed=seed,budget=budget,epoch=epoch,stage=stage,val_loss=val_loss,
                val_macro_f1=score,backbone_lr=lrs[0] if stage == 'finetune' else 0.,head_lr=lrs[-1],
                bad_epochs=bad,microbatch=micro,gradient_accumulation=cfg['effective_batch']//micro,
                trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),checkpoint_s=0.)
            history.append(row)
            current = {'identity':identity,'model':net.state_dict(),'optimizer':opt.state_dict(),
                'scheduler':sched.state_dict() if sched else None,'epoch':epoch,'stage':stage,
                'history':history,'best':best,'best_epoch':best_epoch,'bad_epochs':bad,'finished':finished,
                'early_stopped':early_stop,'active_wall_s':active_prior+time.perf_counter()-active_start,
                'rng':rng_state([dl,vl])}
            t = time.perf_counter()
            if improved:
                atomic_torch(best_path,{'identity':identity,'model':net.state_dict(),'epoch':epoch,'score':score})
            atomic_torch(last_path,current)
            row['checkpoint_s'] = time.perf_counter()-t
            pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
            atomic_json(out/'progress.json',{'last_checkpoint_sha256':sha(last_path),'history':history,
                'active_wall_s':active_prior+time.perf_counter()-active_start})
            memory = mon.summary()
            for key in ['peak_sampled_rss_bytes','peak_sampled_system_used_bytes','peak_sampled_swap_used_bytes']:
                values = [x for x in [memory.get(key),prior_memory.get(key)] if x is not None]
                memory[key] = max(values) if values else None
            memory['cuda_peak_allocated_bytes'] = max(torch.cuda.max_memory_allocated(device),prior_memory.get('cuda_peak_allocated_bytes',0))
            memory['cuda_peak_reserved_bytes'] = max(torch.cuda.max_memory_reserved(device),prior_memory.get('cuda_peak_reserved_bytes',0))
            atomic_json(out/'resume_memory_summary.json',memory)
            pd.DataFrame(mon.rows).to_csv(memory_file,index=False)
            print(f'{model} budget={budget} seed={seed} epoch={epoch} {stage}: val_F1={score:.6f} best={best:.6f} train={row["train_s"]:.1f}s val={row["val_s"]:.1f}s',flush=True)
            from .formal_reports import epoch_eta
            epoch_eta(history,model,budget,seed)
        sync(device)
        train_wall = active_prior+time.perf_counter()-active_start
        if state and finished:
            train_wall = active_prior  # Finalization after an already-finished saved training run.
        trained_backbone_updated = not torch.equal(initial_backbone,backbone.detach().cpu())
        t = time.perf_counter()
        saved = torch.load(best_path,map_location='cpu',weights_only=False)
        net.load_state_dict(saved['model'])
        probability,_ = predict(net,vl,weights,device)
        sync(device)
        if abs(selection_score(val,probability)-best) > 1e-10:
            raise RuntimeError('Best checkpoint validation Macro-F1 failed to reproduce.')
        if bn_initial and not all(torch.equal(bn_initial[k],net.state_dict()[k].cpu()) for k in bn_initial):
            raise RuntimeError('ResNet BN running statistics changed.')
        selected_backbone_updated = not torch.equal(initial_backbone,backbone.detach().cpu())
        if not trained_backbone_updated:
            raise RuntimeError('No backbone update in the completed full-parameter training run.')
        metrics = write_predictions(out,val,probability,model,seed,budget,'validation')
        verify_s = time.perf_counter()-t
        cuda_current = max(torch.cuda.max_memory_allocated(device),prior_memory.get('cuda_peak_allocated_bytes',0))
        cuda_reserved = max(torch.cuda.max_memory_reserved(device),prior_memory.get('cuda_peak_reserved_bytes',0))
    pd.DataFrame(mon.rows).to_csv(memory_file,index=False)
    old_runtime = read(out/'resume_memory_summary.json') if (out/'resume_memory_summary.json').exists() else {}
    mem = mon.summary()
    for k in ['peak_sampled_rss_bytes','peak_sampled_system_used_bytes','peak_sampled_swap_used_bytes']:
        mem[k] = max(x for x in [mem.get(k),old_runtime.get(k)] if x is not None) if any(x is not None for x in [mem.get(k),old_runtime.get(k)]) else None
    mem.update(cuda_peak_allocated_bytes=cuda_current,cuda_peak_reserved_bytes=cuda_reserved)
    atomic_json(out/'resume_memory_summary.json',mem)
    drivers = sorted({r['driver_version'] for r in read(out/'environment_observations.json')
                      if r['action'] != 'verification_only' and r.get('driver_version')})
    runtime = {'model':model,'seed':seed,'budget':budget,'device':str(device),'device_name':env['device']['name'],
        'training_driver_versions':drivers,
        'load_pretrained_s':load_s,'training_wall_s':train_wall,'final_restore_validation_s':verify_s,
        'timing_scope':'active train/validation/checkpoint wall time, excludes pretrained load, interruptions and final restore check; a crash may lose uncommitted current-epoch time',
        'total_parameters':total_params,'trainable_parameters_head':head_params,'trainable_parameters_finetune':total_params,
        'microbatch':micro,'gradient_accumulation':cfg['effective_batch']//micro,'train_images':len(train),
        'epochs':len(history),'best_epoch':best_epoch,'cuda_peak_allocated_bytes':cuda_current,
        'cuda_peak_reserved_bytes':cuda_reserved,**mem}
    atomic_json(out/'runtime.json',runtime)
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    files = [best_path,last_path,out/'execution_lock.json',out/'training_history.csv',out/'runtime.json',
             out/'validation_image.csv',out/'validation_lesion.csv',out/'validation_metrics.csv',out/'validation_class_metrics.csv']
    result = {'status':'completed','model':model,'seed':seed,'budget':budget,'identity':identity,
        'best_epoch':best_epoch,'epochs':len(history),'best_validation_macro_f1':best,'metrics':metrics,
        'best_checkpoint':str(best_path.relative_to(ROOT)),'last_checkpoint':str(last_path.relative_to(ROOT)),
        'checkpoint_restore_passed':True,'BN_statistics_fixed':bool(bn_initial),
        'last_backbone_updated':trained_backbone_updated,'selected_backbone_updated':selected_backbone_updated,
        'runtime':runtime,'artifacts':{str(p.relative_to(ROOT)):sha(p) for p in files}}
    atomic_json(out/'result.json',result)
    del net,opt,sched,saved,state,current
    gc.collect()
    torch.cuda.empty_cache()
    return result

def gate(stage):
    state = read(MAIN/'stage_status.json')
    if state.get('test_started') or (MAIN/'test_checkpoint_lock.json').exists():
        raise RuntimeError('Test evaluation has been locked/started; further model training is prohibited.')
    for earlier in STAGES[:STAGES.index(stage)]:
        if state['stages'][earlier]['status'] != 'completed':
            raise RuntimeError(f'Complete earlier stage {earlier} before {stage}.')

def preflight_existing_runs(model,budget,micro):
    """Inspect every seed, including skipped seeds, before ANY smoke/optimizer step."""
    seeds = configuration()['seeds'] if budget == 'full' else [0]
    for seed in seeds:
        out,ck = run_paths(model,seed,budget)
        paths = [out/'execution_lock.json',out/'result.json']
        existing = [p for p in paths if p.exists()]
        if not existing and (ck/'last.pt').exists():
            raise RuntimeError(f'Missing execution lock for seed {seed}; restore its metadata or archive-stage first.')
        for path in existing:
            record = read(path)
            identity = record.get('identity',record)
            if any(identity.get(k) != v for k,v in [('model',model),('seed',seed),('budget',budget)]):
                raise RuntimeError(f'Existing run identity mismatch: {path}')
            if identity.get('microbatch') != micro:
                raise RuntimeError(f'Existing seed {seed} uses microbatch={identity.get("microbatch")}, requested {micro}. Use archive-stage for the whole model before changing microbatch.')

def train_model(model,budget,seeds,micro,env):
    cfg = configuration()
    stage = stage_name(model,budget)
    if budget == 'half' and (model not in cfg['robustness']['models'] or seeds != [0]):
        raise ValueError('50% budget allows ResNet18/DeiT-Tiny seed=0 only.')
    expected = cfg['models'][model]['microbatch']
    micro = micro or expected
    if micro <= 0 or micro > expected or cfg['effective_batch']%micro:
        raise ValueError('Microbatch must be a positive divisor of 32 no larger than the fixed starting value.')
    if sorted(set(seeds)) != seeds or any(s not in cfg['seeds'] for s in seeds):
        raise ValueError('Seeds must be unique, sorted, and drawn from [0,1,2].')
    protocol()
    gate(stage)
    preflight_existing_runs(model,budget,micro)
    require_data()
    state_update(stage,'running',pid=os.getpid(),process_exit_verified=False,started_at=now())
    try:
        for seed in seeds:
            result = run_seed(model,seed,budget,micro,env)
            print('SEED COMPLETED:',json.dumps({'model':model,'seed':seed,'metrics':result['metrics'],
                  'training_wall_s':result['runtime']['training_wall_s']}),flush=True)
        wanted = cfg['seeds'] if budget == 'full' else [0]
        completed = [s for s in wanted if (run_paths(model,s,budget)[0]/'result.json').exists()]
        if completed == wanted:
            results = [verify_result(model,s,budget) for s in wanted]
            if len({r['identity']['microbatch'] for r in results}) != 1:
                raise RuntimeError('Cannot combine seeds with different microbatch configurations.')
            state_update(stage,'completed',pid=os.getpid(),process_state='returning',completed_at=now())
        else:
            state_update(stage,'partial',pid=os.getpid(),process_state='returning',completed_seeds=completed)
        from .formal_reports import stage_report
        stage_report(model,budget)
    except BaseException as exc:
        state_update(stage,'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                     pid=os.getpid(),process_state='returning',error=repr(exc))
        raise

def smoke(model,device,out,micro_override=None):
    """Two bounded real-image updates, isolated from all experiment states."""
    import tempfile
    seed_all(0)
    torch.set_num_threads(2) if device.type == 'cpu' else None
    cfg = configuration()
    micro = 2 if device.type == 'cpu' else (micro_override or cfg['models'][model]['microbatch'])
    frame = manifest('train').iloc[:micro*2]
    dl = loader(frame,micro,0,True,device)
    net = make_model(model).to(device)
    weights = torch.ones(7,device=device)
    report = {'model':model,'device':str(device),'microbatch':micro,'scope':'bounded smoke only; not formal training',
              'input_shape':[micro,3,224,224],'output_shape':[micro,7],'stages':[]}
    for stage in ['head','finetune']:
        set_stage(net,stage)
        opt,sched = learning_objects(net,stage,cfg)
        head = head_parameters(net)[0]
        body = next(p for p in net.parameters() if id(p) not in {id(x) for x in head_parameters(net)})
        before_head,before_body = head.detach().cpu().clone(),body.detach().cpu().clone()
        sync(device)
        start = time.perf_counter()
        row = train_epoch(net,dl,opt,weights,device,2,max_batches=2,verify_grad=True)
        sync(device)
        row['seconds'] = time.perf_counter()-start
        row.update(stage=stage,head_changed=not torch.equal(before_head,head.detach().cpu()),
                   backbone_changed=not torch.equal(before_body,body.detach().cpu()))
        if not row['head_changed'] or row['backbone_changed'] != (stage == 'finetune'):
            raise RuntimeError('Smoke trainability/update check failed.')
        report['stages'].append(row)
    net.eval()
    x,_ = next(iter(dl))
    with torch.no_grad():
        expected = net(x.to(device)).cpu()
    with tempfile.TemporaryDirectory(prefix='derma-smoke-') as temp:
        path = Path(temp)/'smoke.pt'
        atomic_torch(path,{'model':net.state_dict(),'optimizer':opt.state_dict()})
        saved = torch.load(path,map_location='cpu',weights_only=False)
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        with torch.no_grad():
            actual = net(x.to(device)).cpu()
        if not torch.allclose(expected,actual,atol=1e-6):
            raise RuntimeError('Smoke checkpoint recovery failed.')
    report['checkpoint_restore_passed'] = True
    from .formal_runtime import code_identity
    report['code_sha256'] = code_identity()
    atomic_json(out/f'{model}_{device.type}_smoke.json',report)
    print('SMOKE PASSED:',model,device,flush=True)
    del net,opt,sched,saved
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return report
