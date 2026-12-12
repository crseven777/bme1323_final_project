#!/usr/bin/env python3
"""Formal experiment CLI: one requested stage per call; no automatic model queue."""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from src.common import ROOT, sha
from src.formal_runtime import (MAIN, MODELS, STAGES, atomic_json, code_identity, configuration,
    cuda_device, environment, exclusive, now, platform_output, prepare_subset, protocol, read, run_paths, stage_name, state_update)


def verify_stage(model, budget, mark_exited=False):
    from src.formal_training import verify_result
    stage = stage_name(model, budget)
    wanted = [0, 1, 2] if budget == 'full' else [0]
    found = [s for s in wanted if (run_paths(model, s, budget)[0] / 'result.json').exists()]
    for seed in found:
        verify_result(model, seed, budget)
    if mark_exited:
        record = read(MAIN / 'stage_status.json')['stages'][stage]
        pid = record.get('pid')
        if not isinstance(pid,int) or pid <= 0:
            raise RuntimeError('No valid training PID recorded; stage has not started or its process metadata is incomplete.')
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            state_update(stage, 'completed' if found == wanted else 'partial', process_state='exited', process_exit_verified=True)
        except PermissionError as exc:
            raise RuntimeError(f'Cannot verify process {pid} because access was denied; leaving exit status unverified.') from exc
        else:
            raise RuntimeError(f'Process {pid} still exists; cannot mark exited.')
    print(json.dumps({'stage': stage, 'verified_seeds': found, 'completed': found == wanted,
        'next_stage_started': False, 'process_exit_checked': mark_exited}, ensure_ascii=False), flush=True)


def verify_test(mark_exited=False):
    state = read(MAIN/'stage_status.json')['stages']['test_statistics']
    if state['status'] != 'completed':
        raise RuntimeError('The test/statistics stage is not complete.')
    artifact = read(MAIN/'final_report_artifacts.json')
    if artifact['test_lock_sha256'] != sha(MAIN/'test_checkpoint_lock.json'):
        raise RuntimeError('Final report/test lock mismatch.')
    for rel,digest in artifact['files'].items():
        if sha(ROOT/rel) != digest:
            raise RuntimeError(f'Final result artifact changed: {rel}')
    if mark_exited:
        pid = state.get('pid')
        if not isinstance(pid,int) or pid <= 0:
            raise RuntimeError('No valid test process PID recorded.')
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            state_update('test_statistics','completed',process_state='exited',process_exit_verified=True)
        except PermissionError as exc:
            raise RuntimeError('Cannot verify test process exit; leaving status unverified.') from exc
        else:
            raise RuntimeError('Test process still exists.')
    print('Test/statistics artifacts verified; no model was started.',flush=True)


def archive_stage(model, budget, confirmed):
    if not confirmed:
        raise RuntimeError('Archiving requires --confirm-archive; all seeds of this model stage move together.')
    stage = stage_name(model, budget)
    state = read(MAIN / 'stage_status.json')
    if state.get('test_started') or (MAIN / 'test_checkpoint_lock.json').exists():
        raise RuntimeError('Cannot restart training after the test lock.')
    if any(state['stages'][s]['status'] != 'awaiting_user_start' for s in STAGES[STAGES.index(stage)+1:]):
        raise RuntimeError('A later stage has already started; do not silently revise this experiment.')
    folder = ROOT / f'archives/{stage}_{time.time_ns()}'
    folder.mkdir(parents=True)
    out, ck = run_paths(model, 0, budget)
    for source, label in [(out.parent, 'outputs'), (ck.parent, 'checkpoints')]:
        if source.exists():
            shutil.move(str(source), str(folder / label))
    for name in [f'{stage}_summary.json', f'{stage}_report_zh.md']:
        source = MAIN / 'stages' / name
        if source.exists():
            shutil.move(str(source), str(folder / name))
    atomic_json(folder / 'previous_stage_status.json', state['stages'][stage])
    state_update(stage, 'awaiting_user_start', archive=str(folder.relative_to(ROOT)), process_state='not_started')
    print('Archived without deleting:', folder)


def legacy(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['PCA_LogReg'])
    p.add_argument('--seed', type=int, choices=[0], default=0)
    p.add_argument('--environment-only', action='store_true')
    p.add_argument('--environment-tag', default='current')
    args = p.parse_args(argv)
    if args.environment_only:
        return environment(False)
    if args.model != 'PCA_LogReg':
        p.error('Explicit --model PCA_LogReg required.')
    with exclusive():
        from src.main_pca import run
        return run()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith('--') and argv[0] not in ['--help', '-h']:
        return legacy(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('status')
    p = subs.add_parser('environment'); p.add_argument('--require-cuda', action='store_true')
    p = subs.add_parser('prepare-data'); p.add_argument('--download', action='store_true')
    p = subs.add_parser('prepare-weights'); p.add_argument('--model', choices=MODELS)
    subs.add_parser('prepare-subset')
    subs.add_parser('verify-pca')
    p = subs.add_parser('smoke'); p.add_argument('--model', choices=MODELS, required=True); p.add_argument('--cpu-check', action='store_true')
    p.add_argument('--microbatch', type=int)
    p = subs.add_parser('train'); p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--budget', choices=['full', 'half'], default='full'); p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--microbatch', type=int)
    p = subs.add_parser('verify-stage'); p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--budget', choices=['full', 'half'], default='full'); p.add_argument('--mark-exited', action='store_true')
    p = subs.add_parser('archive-stage'); p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--budget', choices=['full', 'half'], default='full'); p.add_argument('--confirm-archive', action='store_true')
    p = subs.add_parser('test'); p.add_argument('--authorize-test', action='store_true')
    p = subs.add_parser('verify-test'); p.add_argument('--mark-exited', action='store_true')
    p = subs.add_parser('report'); p.add_argument('--final', action='store_true'); p.add_argument('--model', choices=MODELS)
    p.add_argument('--budget', choices=['full', 'half'], default='full')
    args = parser.parse_args(argv)
    if args.command == 'status':
        protocol()
        print(json.dumps(read(MAIN / 'stage_status.json'), ensure_ascii=False, indent=2))
        return
    with exclusive():
        protocol()
        if args.command == 'environment':
            print(json.dumps(environment(args.require_cuda), ensure_ascii=False, indent=2))
        elif args.command == 'prepare-data':
            from src.formal_data import prepare_data
            print(json.dumps(prepare_data(args.download), indent=2))
        elif args.command == 'prepare-weights':
            from src.formal_data import weight_path
            for model in [args.model] if args.model else MODELS:
                print(model, weight_path(model, True))
        elif args.command == 'prepare-subset':
            print('Fixed 50% subset images:', len(prepare_subset()))
        elif args.command == 'verify-pca':
            from src.formal_evaluation import verify_pca_portable
            print(verify_pca_portable())
        elif args.command == 'smoke':
            import torch
            from src.formal_data import require_data
            from src.formal_training import smoke
            if args.cpu_check:
                device, out = torch.device('cpu'), ROOT / 'outputs/code_checks/cpu_smoke'
            else:
                environment(True)
                device, out = cuda_device(), ROOT / 'outputs/platform/ubuntu/smoke'
                require_data()
            if args.microbatch and (args.microbatch <= 0 or 32 % args.microbatch or args.microbatch > configuration()['models'][args.model]['microbatch']):
                raise ValueError('Invalid smoke microbatch.')
            smoke(args.model, device, out, args.microbatch)
        elif args.command == 'train':
            from src.formal_data import require_data
            from src.formal_training import gate, preflight_existing_runs, smoke, train_model
            if args.budget == 'half' and args.model not in configuration()['robustness']['models']:
                raise ValueError('50% robustness is restricted to ResNet18 and DeiT-Tiny.')
            gate(stage_name(args.model, args.budget))
            expected = configuration()['models'][args.model]['microbatch']
            micro = args.microbatch or expected
            if micro <= 0 or micro > expected or configuration()['effective_batch'] % micro:
                raise ValueError('Microbatch must divide the effective batch and not exceed its model default.')
            seeds = args.seeds if args.seeds is not None else ([0] if args.budget == 'half' else [0, 1, 2])
            if sorted(set(seeds)) != seeds or any(s not in [0, 1, 2] for s in seeds) or (args.budget == 'half' and seeds != [0]):
                raise ValueError('Invalid seed list for this stage.')
            preflight_existing_runs(args.model,args.budget,micro)
            env = environment(True)
            require_data()
            if args.budget == 'half':
                prepare_subset()
            folder = ROOT / 'outputs/platform/ubuntu/smoke'
            path = folder / f'{args.model}_cuda_smoke.json'
            if not path.exists() or read(path).get('code_sha256') != code_identity() or read(path).get('microbatch') != micro:
                smoke(args.model, cuda_device(), folder, micro)
            train_model(args.model, args.budget, seeds, args.microbatch, env)
        elif args.command == 'verify-stage':
            verify_stage(args.model, args.budget, args.mark_exited)
        elif args.command == 'archive-stage':
            archive_stage(args.model, args.budget, args.confirm_archive)
        elif args.command == 'test':
            if not args.authorize_test:
                raise RuntimeError('Explicit --authorize-test required; test remains locked.')
            from src.formal_evaluation import evaluate_test
            evaluate_test(True, environment(True))
        elif args.command == 'verify-test':
            verify_test(args.mark_exited)
        elif args.command == 'report':
            from src.formal_reports import final_report, stage_report
            if args.final:
                if read(MAIN / 'stage_status.json')['stages']['test_statistics']['status'] != 'completed':
                    raise RuntimeError('Final test stage has not completed.')
                final_report()
            elif args.model:
                stage_report(args.model, args.budget)
            else:
                parser.error('Specify --model or --final.')
    print('Requested command finished. No next model was started or queued.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        path = platform_output() / 'failures.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as f:
            f.write(json.dumps({'time': now(), 'command': sys.argv, 'error': repr(error), 'traceback': traceback.format_exc()}, ensure_ascii=False) + '\n')
        raise
