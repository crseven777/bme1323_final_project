"""Explicitly authorized final test stage, locked to all completed checkpoints."""
import gc
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from .common import ROOT,sha
from .formal_runtime import (MAIN,MODELS,STAGES,analysis_code_identity,atomic_json,configuration,cuda_device,freeze_json,
                            manifest,platform_output,protocol,read,run_paths,stage_name,state_update,sync,verify_analysis_identity)
from .formal_data import arrays,loader,make_model,require_data,write_predictions
from .formal_training import predict,verify_result
from .metrics import selection_score

def frozen_checkpoints():
    protocol()
    state = read(MAIN/'stage_status.json')
    for stage in STAGES[:-1]:
        if state['stages'][stage]['status'] != 'completed':
            raise RuntimeError(f'Test blocked: unfinished stage {stage}')
    pca = read(MAIN/'PCA_LogReg_stage_summary.json')
    for rel,digest in pca['artifact_sha256'].items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError(f'PCA artifact changed: {rel}')
    runs,reference_execution,drivers = [],None,set()
    for budget,models,seeds in [('full',MODELS,[0,1,2]),('half',MODELS[:2],[0])]:
        for model in models:
            for seed in seeds:
                r = verify_result(model,seed,budget)
                signature = {k:r['identity'][k] for k in ['profile','versions','cuda_build','device']}
                if reference_execution is not None and reference_execution != signature:
                    raise RuntimeError('Deep runs used different CUDA environments/hardware; review before combining them.')
                reference_execution = signature
                drivers.update(r['runtime'].get('training_driver_versions',[]))
                path = ROOT/r['best_checkpoint']
                runs.append({'model':model,'seed':seed,'budget':budget,'checkpoint':r['best_checkpoint'],
                    'checkpoint_sha256':sha(path),'result_sha256':sha(run_paths(model,seed,budget)[0]/'result.json')})
    value = {'protocol_sha256':sha(MAIN/'protocol_lock.json'),
        'test_manifest_sha256':sha(MAIN/'test_manifest.csv'),
        'PCA_checkpoint':pca['best_checkpoint'],'PCA_checkpoint_sha256':sha(ROOT/pca['best_checkpoint']),
        'runs':runs,'analysis_code_sha256':analysis_code_identity(),
        'selection_rule':'validation only; no training after this file is created'}
    freeze_json(MAIN/'test_checkpoint_lock.json',value)
    warning = 'NVIDIA driver versions differed during training; results retain driver provenance and cross-driver bitwise reproducibility is not assumed.' if len(drivers)>1 else None
    atomic_json(MAIN/'test_execution_warnings.json',{'training_driver_versions':sorted(drivers),'warning':warning})
    if warning:
        warnings.warn(warning,RuntimeWarning)
    return value

def pca_probabilities(frame):
    from PIL import Image
    path = ROOT/'checkpoints/main/PCA_LogReg_best.joblib'
    saved = joblib.load(path)
    src = arrays()
    x = np.stack([np.asarray(Image.fromarray(src[r.official_split][r.original_index]).resize(
        (64,64),Image.Resampling.BILINEAR),dtype=np.float32).ravel()/255 for r in frame.itertuples()])
    z = saved['pca'].transform(x)[:,:saved['dimension']]
    return saved['classifier'].predict_proba(saved['scaler'].transform(z))

def verify_pca_portable():
    frame = manifest('val')
    probability = pca_probabilities(frame)
    saved = pd.read_csv(MAIN/'predictions/PCA_LogReg_seed0_validation_image.csv')
    original = saved[[f'p{i}' for i in range(7)]].values
    error = float(np.max(np.abs(probability-original)))
    if error > 1e-4 or not np.array_equal(probability.argmax(1),original.argmax(1)):
        raise RuntimeError('PCA validation differs across platforms; investigate before test evaluation.')
    result = {'passed':True,'max_probability_error':error,'all_argmax_identical':True,
              'device':'CPU','original_PCA_training_device':'Mac CPU','no_refit':True}
    atomic_json(platform_output()/'pca_portability_check.json',result)
    return result

def evaluate_test(authorized,env):
    if not authorized:
        raise RuntimeError('Final test requires the explicit --authorize-test flag.')
    try:
        return _evaluate_test(env)
    except BaseException as exc:
        state = read(MAIN/'stage_status.json')
        if state.get('test_started') or (MAIN/'test_checkpoint_lock.json').exists():
            state_update('test_statistics','interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                         pid=os.getpid(),process_state='returning',process_exit_verified=False,error=repr(exc))
        raise

def _evaluate_test(env):
    device = cuda_device()
    require_data()
    # Verify numerical portability using validation before generating any test result.
    verify_pca_portable()
    lock = frozen_checkpoints()
    state = read(MAIN/'stage_status.json')
    state['test_started'] = True
    atomic_json(MAIN/'stage_status.json',state)
    state_update('test_statistics','running',pid=os.getpid(),process_exit_verified=False)
    test = manifest('test')
    output = MAIN/'test'
    output.mkdir(exist_ok=True)
    lock_hash = sha(MAIN/'test_checkpoint_lock.json')
    entries = [{'model':'PCA_LogReg','seed':0,'budget':'full'}]+lock['runs']
    for entry in entries:
        name,seed,budget = entry['model'],entry['seed'],entry['budget']
        out = output/f'{name}_{budget}_seed{seed}'
        completion = out/'complete.json'
        if completion.exists():
            saved = read(completion)
            if saved['test_lock_sha256'] != lock_hash or any(sha(ROOT/p) != h for p,h in saved['artifacts'].items()):
                raise RuntimeError('Existing test outputs do not match the locked evaluation.')
            continue
        sync(device)
        start = time.perf_counter()
        if name == 'PCA_LogReg':
            probability = pca_probabilities(test)
            eval_device = 'cpu'
        else:
            net = make_model(name,pretrained=False).to(device)
            saved = torch.load(ROOT/entry['checkpoint'],map_location='cpu',weights_only=False)
            net.load_state_dict(saved['model'])
            micro = configuration()['models'][name]['microbatch']
            # Use recorded successful microbatch if reduced after a documented OOM.
            micro = saved['identity']['microbatch']
            train = manifest('train',budget)
            weights = torch.tensor(len(train)/(7*np.bincount(train.label,minlength=7)),dtype=torch.float32,device=device)
            probability,_ = predict(net,loader(test,micro,123456,False,device),weights,device)
            eval_device = str(device)
            del net,saved
            gc.collect()
            torch.cuda.empty_cache()
        sync(device)
        elapsed = time.perf_counter()-start
        write_predictions(out,test,probability,name,seed,budget,'test')
        artifacts = {str(p.relative_to(ROOT)):sha(p) for p in out.iterdir()
                     if p.is_file() and p.name != 'complete.json' and p.suffix != '.tmp'}
        atomic_json(completion,{'test_lock_sha256':lock_hash,'model':name,'seed':seed,'budget':budget,
            'test_inference_and_load_s':elapsed,'device':eval_device,'artifacts':artifacts})
        print('TEST EVALUATED:',name,budget,seed,flush=True)
    from .formal_statistics import analyze_saved_test
    analyze_saved_test()
    from .formal_reports import final_report
    final_report()
    state_update('test_statistics','completed',pid=os.getpid(),process_state='returning')
    return {'status':'completed','test_checkpoint_lock_sha256':lock_hash}
