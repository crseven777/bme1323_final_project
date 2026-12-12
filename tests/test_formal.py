"""Algebra/control-flow tests only; synthetic fixtures never become experiment results."""
import copy
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import formal_runtime as runtime
from src.formal_training import learning_objects,set_stage,train_epoch,update_selection
from src.formal_statistics import macro_f1_fixed,paired_bootstrap
from sklearn.metrics import f1_score

class Tiny(torch.nn.Module):
    """Small optimizer/RNG fixture, not a benchmark model."""
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.BatchNorm1d(8),torch.nn.Dropout(.25),torch.nn.ReLU())
        self.head = torch.nn.Linear(8,7)
    def get_classifier(self):
        return self.head
    def forward(self,x):
        return self.head(self.body(x))

class RandomInputs(torch.utils.data.Dataset):
    def __len__(self):
        return 11
    def __getitem__(self,i):
        return torch.arange(5,dtype=torch.float32)/5+torch.rand(5)*.1+i*.01,i%7

def dl(seed):
    return torch.utils.data.DataLoader(RandomInputs(),batch_size=4,shuffle=True,
        generator=torch.Generator().manual_seed(seed))

def test_incomplete_accumulation_exact_weighted_gradient():
    torch.manual_seed(0)
    parameter = torch.nn.Parameter(torch.randn(11,7))
    initial = parameter.detach().clone()
    target = torch.arange(11)%7
    weights = torch.arange(1,8,dtype=torch.float32)
    reference = initial.clone().requires_grad_()
    torch.nn.functional.cross_entropy(reference,target,weight=weights).backward()
    expected = initial-.1*reference.grad
    class LogitTable(torch.nn.Module):
        def __init__(self,p):
            super().__init__(); self.p = p
        def forward(self,index):
            return self.p[index]
    net = LogitTable(parameter)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.arange(11),target),batch_size=4)
    opt = torch.optim.SGD(net.parameters(),lr=.1)
    row = train_epoch(net,loader,opt,weights,torch.device('cpu'),3,verify_grad=True)
    assert row['batches'] == 3 and row['optimizer_updates'] == 1
    assert torch.allclose(parameter,expected,atol=1e-7)

def test_cosine_exact_locked_epoch_formula():
    cfg = runtime.configuration()
    net = Tiny()
    set_stage(net,'finetune')
    opt,scheduler = learning_objects(net,'finetune',cfg)
    for j in range(1,21):
        factor = (1+np.cos(np.pi*(j-1)/20))/2
        assert opt.param_groups[0]['lr'] == pytest.approx(cfg['backbone_lr']*factor,abs=1e-14)
        assert opt.param_groups[1]['lr'] == pytest.approx(cfg['finetune_head_lr']*factor,abs=1e-14)
        opt.step(); scheduler.step()
    assert opt.param_groups[0]['lr'] == 0

def test_early_stop_head_ties_and_finetune_patience():
    best,bad,improved,stop = update_selection(.6,0,.5,False,5)
    assert (best,bad,improved,stop) == (.6,0,False,False)
    for i,score in enumerate([.6,.5,.4,.6,.3],1):
        best,bad,improved,stop = update_selection(best,bad,score,True,5)
        assert bad == i and stop == (i == 5)
    assert update_selection(best,bad,.7,True,5) == (.7,0,True,False)

def test_epoch_resume_restores_optimizer_scheduler_augmentation_and_loader_rng(tmp_path):
    torch.set_num_threads(2)
    runtime.seed_all(9)
    cfg = runtime.configuration()
    net = Tiny(); set_stage(net,'finetune')
    opt,scheduler = learning_objects(net,'finetune',cfg)
    train,val = dl(9),dl(100009)
    weights = torch.arange(1,8,dtype=torch.float32)
    train_epoch(net,train,opt,weights,torch.device('cpu'),2)
    scheduler.step()
    path = tmp_path/'resume.pt'
    runtime.atomic_torch(path,{'model':net.state_dict(),'optimizer':opt.state_dict(),
        'scheduler':scheduler.state_dict(),'rng':runtime.rng_state([train,val])})
    expected_loss = train_epoch(net,train,opt,weights,torch.device('cpu'),2)['train_loss']
    scheduler.step()
    expected = copy.deepcopy(net.state_dict())
    saved = torch.load(path,map_location='cpu',weights_only=False)
    other = Tiny(); set_stage(other,'finetune'); other.load_state_dict(saved['model'])
    opt2,scheduler2 = learning_objects(other,'finetune',cfg)
    opt2.load_state_dict(saved['optimizer']); scheduler2.load_state_dict(saved['scheduler'])
    train2,val2 = dl(9),dl(100009)
    runtime.restore_rng(saved['rng'],[train2,val2])
    loss = train_epoch(other,train2,opt2,weights,torch.device('cpu'),2)['train_loss']
    scheduler2.step()
    assert loss == expected_loss
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in expected.items())
    assert scheduler.get_last_lr() == scheduler2.get_last_lr()

def test_stage_freeze_and_bn_running_statistics():
    net = Tiny(); set_stage(net,'head')
    assert not any(p.requires_grad for p in net.body.parameters())
    assert all(p.requires_grad for p in net.head.parameters())
    set_stage(net,'finetune')
    assert all(p.requires_grad for p in net.parameters())
    assert net.body[1].training is False and net.body[2].training is True

def test_bootstrap_pairs_same_lesions_and_fixed_7_labels():
    y = np.repeat(np.arange(7),6)
    pred = y.copy(); pred[::3] = (pred[::3]+1)%7
    predictions = {('PCA_LogReg','full',0):pred}
    for m in runtime.MODELS:
        for seed in [0,1,2]:
            predictions[(m,'full',seed)] = pred.copy()
    for m in runtime.MODELS[:2]:
        predictions[(m,'half',0)] = pred.copy()
    summary,draws = paired_bootstrap(y,predictions,100,0)
    assert np.std(draws['main_ResNet18_MacroF1']) > 0
    assert np.array_equal(draws['main_DeiT-Tiny_minus_ResNet18'],np.zeros(100))
    assert np.array_equal(draws['robustness_change_delta50_minus_delta100_seed0'],np.zeros(100))
    assert macro_f1_fixed(y,pred) == pytest.approx(f1_score(y,pred,labels=range(7),average='macro',zero_division=0))
    assert macro_f1_fixed([0,0],[0,0]) == pytest.approx(1/7)
    summary2,draws2 = paired_bootstrap(y,predictions,100,0)
    assert summary.equals(summary2)
    assert all(np.array_equal(draws[k],draws2[k]) for k in draws)

def test_subset_keeps_all_group_images_and_is_repeatable(tmp_path,monkeypatch):
    cfg = runtime.configuration()
    rows = []
    for label in range(7):
        for group in range(6):
            for i in range(group%3+1):
                rows.append({'label':label,'lesion_group':f'{label}_{group}','sample_id':f'{label}_{group}_{i}'})
    full = pd.DataFrame(rows)
    (tmp_path/'outputs/main').mkdir(parents=True)
    full.to_csv(tmp_path/'outputs/main/train_manifest.csv',index=False)
    (tmp_path/'outputs/main/protocol_lock.json').write_text('{}')
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(runtime,'MAIN',tmp_path/'outputs/main')
    monkeypatch.setattr(runtime,'protocol',lambda:{})
    monkeypatch.setattr(runtime,'configuration',lambda:cfg)
    a,b = runtime.prepare_subset(),runtime.prepare_subset()
    assert a.equals(b) and set(a.label) == set(range(7))
    assert a.sample_id.tolist() == full[full.lesion_group.isin(a.lesion_group)].sample_id.tolist()

def test_no_test_without_explicit_authorization_and_completed_stages():
    from src.formal_evaluation import evaluate_test,frozen_checkpoints
    assert not (runtime.MAIN/'test_checkpoint_lock.json').exists()
    with pytest.raises(RuntimeError,match='authorize-test'):
        evaluate_test(False,None)
    with pytest.raises(RuntimeError,match='unfinished stage'):
        frozen_checkpoints()
    assert not (runtime.MAIN/'test_checkpoint_lock.json').exists()

def test_cli_has_no_implicit_or_all_model_training():
    import run_main
    with pytest.raises(SystemExit):
        run_main.main(['train'])
    with pytest.raises(SystemExit):
        run_main.main(['train','--model','all'])

def test_formal_cuda_guard_prevents_mac_training():
    import platform
    if platform.system() != 'Linux':
        with pytest.raises(RuntimeError,match='Ubuntu CUDA'):
            runtime.cuda_device()

def test_saved_prediction_analysis_and_all_final_reports_with_synthetic_fixtures(tmp_path,monkeypatch):
    """Exercise final aggregation/CI/plots in a temporary synthetic tree only."""
    from src import formal_statistics as stats,formal_reports as reports
    from src.formal_data import write_predictions
    from src.common import sha
    root = tmp_path
    main = root/'outputs/main'
    main.mkdir(parents=True)
    entries = [{'model':m,'budget':'full','seed':s} for m in runtime.MODELS for s in [0,1,2]]
    entries += [{'model':m,'budget':'half','seed':0} for m in runtime.MODELS[:2]]
    lock = main/'test_checkpoint_lock.json'
    lock.write_text(json.dumps({'runs':entries,'analysis_code_sha256':runtime.analysis_code_identity()}))
    labels = np.repeat(np.arange(7),4)
    frame = pd.DataFrame({'label':labels,'lesion_group':[f'fixture_{i}' for i in range(len(labels))],
                          'sample_id':[f'fixture:{i}' for i in range(len(labels))]})
    for split in ['train','val','test']:
        frame.to_csv(main/f'{split}_manifest.csv',index=False)
    for entry in [{'model':'PCA_LogReg','budget':'full','seed':0}]+entries:
        m,b,s = entry['model'],entry['budget'],entry['seed']
        probability = np.full((len(labels),7),.05)
        predicted = labels.copy()
        predicted[s::5] = (predicted[s::5]+1)%7
        probability[np.arange(len(labels)),predicted] = .7
        out = main/f'test/{m}_{b}_seed{s}'
        write_predictions(out,frame,probability,m,s,b,'test')
        artifacts = {str(p.relative_to(root)):sha(p) for p in out.iterdir()}
        (out/'complete.json').write_text(json.dumps({'test_lock_sha256':sha(lock),'artifacts':artifacts}))
    monkeypatch.setattr(stats,'ROOT',root); monkeypatch.setattr(stats,'MAIN',main)
    monkeypatch.setattr(stats,'configuration',lambda:{'bootstrap':{'repeats':50,'seed':0}})
    summary = stats.analyze_saved_test()
    assert len(pd.read_csv(main/'final_metrics.csv')) == 24
    primary = summary[summary.comparison == 'main_DeiT-Tiny_minus_ResNet18'].iloc[0]
    assert primary.estimate == 0 and primary.ci_lower == 0 and primary.ci_upper == 0
    def paths(m,s,b='full'):
        return root/f'outputs/{b}/runs/{m}/seed{s}',root/f'checkpoints/{b}/{m}/seed{s}'
    for entry in entries:
        m,b,s = entry['model'],entry['budget'],entry['seed']
        out,_ = paths(m,s,b); out.mkdir(parents=True)
        (out/'runtime.json').write_text(json.dumps({'model':m,'budget':b,'seed':s,'device_name':'synthetic fixture',
            'training_wall_s':10.,'cuda_peak_allocated_bytes':1000,'cuda_peak_reserved_bytes':2000}))
        pd.DataFrame({'epoch':range(1,6),'train_loss':[2,1.8,1.5,1.2,1.],
                      'val_loss':[2,1.9,1.6,1.5,1.4],'val_macro_f1':[.1,.2,.3,.4,.5]}).to_csv(out/'training_history.csv',index=False)
    pd.DataFrame([{'training_selection_wall_s':2.}]).to_csv(main/'runtime_summary.csv',index=False)
    monkeypatch.setattr(reports,'ROOT',root); monkeypatch.setattr(reports,'MAIN',main)
    monkeypatch.setattr(reports,'run_paths',paths)
    reports.final_report()
    assert len(list((main/'figures/final').glob('*.png'))) == 8
    assert (main/'main_report_zh.md').exists()
    assert len((main/'experiment_summary_en.md').read_text().split()) <= 400

def test_report_and_stats_changes_do_not_invalidate_training_identity(tmp_path,monkeypatch):
    core_paths = list(runtime.code_identity())
    analysis_paths = list(runtime.analysis_code_identity())
    for name in set(core_paths+analysis_paths+['src/formal_reports.py']):
        p = tmp_path/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(name)
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    core,analysis = runtime.code_identity(),runtime.analysis_code_identity()
    (tmp_path/'src/formal_reports.py').write_text('font size changed')
    (tmp_path/'src/formal_statistics.py').write_text('statistical implementation changed before test')
    assert runtime.code_identity() == core
    assert runtime.analysis_code_identity() != analysis
    with pytest.raises(RuntimeError,match='after the test lock'):
        runtime.verify_analysis_identity({'analysis_code_sha256':analysis})
    (tmp_path/'src/formal_training.py').write_text('training changed')
    assert runtime.code_identity() != core

def test_driver_changes_record_warning_without_changing_resume_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'protocol',lambda:{'manifest_sha256':{'train':'train','val':'val'}})
    a = {'versions':{'torch':'fixed'},'torch_cuda_build':'12.6','device':{'name':'RTX 4060'},
         'nvidia_driver':{'stdout':'560'}}
    b = copy.deepcopy(a); b['nvidia_driver']['stdout'] = '570'
    assert runtime.execution_identity('ResNet18',0,'full',16,a) == runtime.execution_identity('ResNet18',0,'full',16,b)
    runtime.observe_environment(tmp_path,a,'start')
    with pytest.warns(RuntimeWarning,match='driver changed'):
        runtime.observe_environment(tmp_path,b,'resume')
    history = runtime.read(tmp_path/'environment_observations.json')
    assert [x['driver_version'] for x in history] == ['560','570'] and history[-1]['driver_changed']

def test_skipped_seed_microbatch_conflict_is_rejected_before_any_compute(tmp_path,monkeypatch):
    import run_main
    from src import formal_training as training
    def paths(model,seed,budget):
        return tmp_path/f'{model}/{budget}/seed{seed}',tmp_path/f'checkpoints/{model}/{budget}/seed{seed}'
    out,_ = paths('ResNet18',0,'full'); out.mkdir(parents=True)
    identity = {'model':'ResNet18','budget':'full','seed':0,'microbatch':16}
    (out/'execution_lock.json').write_text(json.dumps(identity))
    monkeypatch.setattr(training,'run_paths',paths)
    monkeypatch.setattr(training,'gate',lambda _:None)
    monkeypatch.setattr(training,'protocol',lambda:None)
    def forbidden(*args,**kwargs):
        pytest.fail('No CUDA initialization, smoke or seed training should run for a known conflict.')
    monkeypatch.setattr(training,'require_data',forbidden)
    monkeypatch.setattr(training,'run_seed',forbidden)
    monkeypatch.setattr(run_main,'environment',forbidden)
    with pytest.raises(RuntimeError,match='archive-stage'):
        training.train_model('ResNet18','full',[1,2],8,None)
    with pytest.raises(RuntimeError,match='archive-stage'):
        run_main.main(['train','--model','ResNet18','--seeds','1','2','--microbatch','8'])
    training.preflight_existing_runs('ResNet18','full',16)

@pytest.mark.parametrize('error,expected',[(KeyboardInterrupt(),'interrupted'),(RuntimeError('fixture'),'failed')])
def test_test_stage_errors_update_status_without_real_test(tmp_path,monkeypatch,error,expected):
    from src import formal_evaluation as evaluation
    (tmp_path/'stage_status.json').write_text(json.dumps({'test_started':True}))
    monkeypatch.setattr(evaluation,'MAIN',tmp_path)
    changes = []
    monkeypatch.setattr(evaluation,'state_update',lambda *a,**kw:changes.append((a,kw)))
    def fail(_):
        raise error
    monkeypatch.setattr(evaluation,'_evaluate_test',fail)
    with pytest.raises(type(error)):
        evaluation.evaluate_test(True,{})
    assert changes[0][0] == ('test_statistics',expected)
    assert changes[0][1]['process_exit_verified'] is False

def test_platform_diagnostics_do_not_overwrite_ubuntu_from_mac(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(runtime.platform,'system',lambda:'Darwin')
    monkeypatch.setattr(runtime,'cuda_settings',lambda:None)
    monkeypatch.setattr(runtime,'profile',lambda:{'device_index':0})
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(runtime,'safe_command',lambda _:{'returncode':0,'stdout':'fixture','stderr':''})
    runtime.environment(False)
    assert (tmp_path/'outputs/platform/darwin/environment_latest.json').exists()
    assert not (tmp_path/'outputs/platform/ubuntu').exists()

def test_missing_pid_and_permission_denial_do_not_mark_exited(tmp_path,monkeypatch):
    import run_main
    monkeypatch.setattr(run_main,'run_paths',lambda *a:(tmp_path/'run',tmp_path/'checkpoint'))
    monkeypatch.setattr(run_main,'read',lambda _:{'stages':{'ResNet18':{}}})
    with pytest.raises(RuntimeError,match='No valid training PID'):
        run_main.verify_stage('ResNet18','full',True)
    monkeypatch.setattr(run_main,'read',lambda _:{'stages':{'ResNet18':{'pid':1234}}})
    def denied(*args):
        raise PermissionError('fixture')
    monkeypatch.setattr(run_main.os,'kill',denied)
    with pytest.raises(RuntimeError,match='leaving exit status unverified'):
        run_main.verify_stage('ResNet18','full',True)

def test_archive_rejects_later_partial_stage(tmp_path,monkeypatch):
    import run_main
    state = {'stages':{s:{'status':'awaiting_user_start'} for s in runtime.STAGES}}
    state['stages']['DeiT-Tiny']['status'] = 'partial'
    monkeypatch.setattr(run_main,'ROOT',tmp_path)
    monkeypatch.setattr(run_main,'MAIN',tmp_path/'outputs/main')
    monkeypatch.setattr(run_main,'read',lambda _:state)
    with pytest.raises(RuntimeError,match='later stage has already started'):
        run_main.archive_stage('ResNet18','full',True)
    assert not (tmp_path/'archives').exists()

def test_table_displays_integer_memory_without_decimal_padding():
    from src.formal_reports import table
    text = table(pd.DataFrame({'memory_bytes':[np.nan,1024.],'metric':[.123456,.0]}))
    assert '1024.00000' not in text and '1024' in text and '0.12346' in text

def test_driver_difference_does_not_block_test_checkpoint_lock(tmp_path,monkeypatch):
    from src import formal_evaluation as evaluation
    for name,text in [('protocol_lock.json','{}'),('test_manifest.csv','metadata only'),
                      ('stage_status.json',json.dumps({'stages':{s:{'status':'completed'} for s in runtime.STAGES}})),
                      ('PCA_LogReg_stage_summary.json',json.dumps({'artifact_sha256':{},'best_checkpoint':'pca.joblib'}))]:
        (tmp_path/name).write_text(text)
    (tmp_path/'pca.joblib').write_bytes(b'fixture')
    def paths(model,seed,budget):
        return tmp_path/f'run_{model}_{seed}_{budget}',tmp_path/'checkpoint'
    def result(model,seed,budget):
        out,_ = paths(model,seed,budget); out.mkdir(exist_ok=True)
        (out/'result.json').write_text('{}')
        cp = out/'best.pt'; cp.write_bytes(b'fixture')
        return {'identity':{'profile':{},'versions':{},'cuda_build':'12.6','device':{'name':'RTX 4060'}},
                'runtime':{'training_driver_versions':['560' if model == 'ResNet18' else '570']},
                'best_checkpoint':str(cp.relative_to(tmp_path))}
    monkeypatch.setattr(evaluation,'ROOT',tmp_path); monkeypatch.setattr(evaluation,'MAIN',tmp_path)
    monkeypatch.setattr(evaluation,'protocol',lambda:{})
    monkeypatch.setattr(evaluation,'run_paths',paths); monkeypatch.setattr(evaluation,'verify_result',result)
    with pytest.warns(RuntimeWarning,match='driver versions differed'):
        lock = evaluation.frozen_checkpoints()
    assert lock['analysis_code_sha256'] == runtime.analysis_code_identity()
    assert (tmp_path/'test_checkpoint_lock.json').exists()
    assert runtime.read(tmp_path/'test_execution_warnings.json')['training_driver_versions'] == ['560','570']

def test_interrupted_completion_tempfile_is_not_locked_as_a_result(tmp_path,monkeypatch):
    """Mock inference only; verify interrupted metadata can be safely retried."""
    from src import formal_evaluation as evaluation,formal_statistics as stats,formal_reports as reports
    frame = pd.DataFrame({'label':range(7),'lesion_group':[f'fixture_{i}' for i in range(7)],
                          'sample_id':[f'fixture:{i}' for i in range(7)]})
    (tmp_path/'test_checkpoint_lock.json').write_text('{}')
    (tmp_path/'stage_status.json').write_text('{}')
    out = tmp_path/'test/PCA_LogReg_full_seed0'; out.mkdir(parents=True)
    (out/'complete.json.tmp').write_text('stale interrupted write')
    monkeypatch.setattr(evaluation,'MAIN',tmp_path); monkeypatch.setattr(evaluation,'ROOT',tmp_path)
    monkeypatch.setattr(evaluation,'cuda_device',lambda:torch.device('cpu'))
    monkeypatch.setattr(evaluation,'require_data',lambda:None)
    monkeypatch.setattr(evaluation,'verify_pca_portable',lambda:None)
    monkeypatch.setattr(evaluation,'frozen_checkpoints',lambda:{'runs':[]})
    monkeypatch.setattr(evaluation,'manifest',lambda _:frame)
    monkeypatch.setattr(evaluation,'state_update',lambda *a,**kw:None)
    calls = []
    def fake_probability(_):
        calls.append('synthetic inference')
        return np.eye(7)*.93+.01
    monkeypatch.setattr(evaluation,'pca_probabilities',fake_probability)
    monkeypatch.setattr(stats,'analyze_saved_test',lambda:None)
    monkeypatch.setattr(reports,'final_report',lambda:None)
    evaluation._evaluate_test({})
    complete = runtime.read(out/'complete.json')
    assert not any(name.endswith('.tmp') for name in complete['artifacts'])
    evaluation._evaluate_test({})
    assert len(calls) == 1
