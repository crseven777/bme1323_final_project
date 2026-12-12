#!/usr/bin/env python3
"""Isolated Section E regression verification in system temporary directory.

Zero writes to any official project directory.
"""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch

ROOT = Path('/home/wll/bme1323/dermamnist_benchmark')
sys.path.insert(0, str(ROOT))

from src import formal_runtime as runtime
from src import formal_training as training
from src import formal_evaluation as evaluation
import run_main


def run_isolated_checks():
    results = {}
    with tempfile.TemporaryDirectory(prefix='derma_accept_e_') as td:
        tmp = Path(td)

        # 1. Skipped-seed microbatch conflict rejected BEFORE CUDA/smoke/training (without touching real .execution.lock)
        orig_paths = training.run_paths
        orig_gate = training.gate
        orig_proto = training.protocol
        orig_req = training.require_data
        orig_seed = training.run_seed
        orig_excl = run_main.exclusive
        orig_env = run_main.environment
        orig_rm_proto = run_main.protocol
        try:
            def mock_paths(m, s, b='full'):
                return tmp / f'mb/{m}/{b}/seed{s}', tmp / f'mb_ck/{m}/{b}/seed{s}'
            out0, _ = mock_paths('ResNet18', 0, 'full')
            out0.mkdir(parents=True)
            (out0 / 'execution_lock.json').write_text(json.dumps({
                'model': 'ResNet18', 'budget': 'full', 'seed': 0, 'microbatch': 16
            }))
            training.run_paths = mock_paths
            training.gate = lambda _: None
            training.protocol = lambda: None
            run_main.protocol = lambda: None
            @contextlib.contextmanager
            def dummy_excl():
                yield
            run_main.exclusive = dummy_excl
            called_forbidden = []
            def forbidden(*a, **kw):
                called_forbidden.append('called')
                raise AssertionError('Should not reach compute/env/data')
            training.require_data = forbidden
            training.run_seed = forbidden
            run_main.environment = forbidden

            caught_api = False
            try:
                training.train_model('ResNet18', 'full', [1, 2], 8, None)
            except RuntimeError as e:
                caught_api = 'archive-stage' in str(e)

            caught_cli = False
            try:
                run_main.main(['train', '--model', 'ResNet18', '--seeds', '1', '2', '--microbatch', '8'])
            except RuntimeError as e:
                caught_cli = 'archive-stage' in str(e)

            results['skipped_seed_microbatch_conflict'] = {
                'passed': bool(caught_api and caught_cli and not called_forbidden),
                'caught_api': caught_api,
                'caught_cli': caught_cli,
                'forbidden_calls': len(called_forbidden),
            }
        finally:
            training.run_paths = orig_paths
            training.gate = orig_gate
            training.protocol = orig_proto
            training.require_data = orig_req
            training.run_seed = orig_seed
            run_main.exclusive = orig_excl
            run_main.environment = orig_env
            run_main.protocol = orig_rm_proto

        # 2. Test authorization & unfinished stage guard in isolated temp dir
        orig_eval_main = evaluation.MAIN
        orig_eval_proto = evaluation.protocol
        try:
            tmain = tmp / 'test_guard'
            tmain.mkdir()
            (tmain / 'stage_status.json').write_text(json.dumps({
                'stages': {s: {'status': 'completed' if s == 'PCA_LogReg' else 'awaiting_user_start'} for s in runtime.STAGES}
            }))
            evaluation.MAIN = tmain
            evaluation.protocol = lambda: {}
            no_auth_blocked = False
            try:
                evaluation.evaluate_test(False, None)
            except RuntimeError as e:
                no_auth_blocked = 'authorize-test' in str(e)

            unfinished_blocked = False
            try:
                evaluation.frozen_checkpoints()
            except RuntimeError as e:
                unfinished_blocked = 'unfinished stage' in str(e)

            results['test_authorization_and_unfinished_stage_guard'] = {
                'passed': bool(no_auth_blocked and unfinished_blocked and not (tmain / 'test_checkpoint_lock.json').exists()),
                'no_auth_blocked': no_auth_blocked,
                'unfinished_blocked': unfinished_blocked,
            }
        finally:
            evaluation.MAIN = orig_eval_main
            evaluation.protocol = orig_eval_proto

        # 3. Post-test-lock blocks gate() and archive_stage() in isolated temp dir
        orig_tr_main = training.MAIN
        orig_rm_main = run_main.MAIN
        orig_rm_root = run_main.ROOT
        try:
            lmain = tmp / 'locked_main'
            lmain.mkdir()
            (lmain / 'stage_status.json').write_text(json.dumps({
                'stages': {s: {'status': 'completed'} for s in runtime.STAGES},
                'test_started': True,
            }))
            (lmain / 'test_checkpoint_lock.json').write_text('{}')
            training.MAIN = lmain
            run_main.MAIN = lmain
            run_main.ROOT = tmp
            gate_blocked = False
            try:
                training.gate('ResNet18')
            except RuntimeError as e:
                gate_blocked = 'prohibited' in str(e)
            archive_blocked = False
            try:
                run_main.archive_stage('ResNet18', 'full', True)
            except RuntimeError as e:
                archive_blocked = 'test lock' in str(e)
            results['post_test_lock_blocks_train_and_archive'] = {
                'passed': bool(gate_blocked and archive_blocked),
                'gate_blocked': gate_blocked,
                'archive_blocked': archive_blocked,
            }
        finally:
            training.MAIN = orig_tr_main
            run_main.MAIN = orig_rm_main
            run_main.ROOT = orig_rm_root

        # 4. Check platform directory separation on disk
        plat_dir = ROOT / 'outputs/platform'
        subdirs = sorted([p.name for p in plat_dir.iterdir() if p.is_dir()]) if plat_dir.exists() else []
        results['platform_dir_separation'] = {
            'passed': 'ubuntu' in subdirs,
            'subdirs_present': subdirs,
            'platform_output_returns_ubuntu_on_linux': str(runtime.platform_output().relative_to(ROOT)) == 'outputs/platform/ubuntu',
        }

    out_path = ROOT / 'outputs/acceptance_gemini_final/verify_section_e_output.json'
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(results, indent=2, ensure_ascii=False))
    assert all(v['passed'] for v in results.values()), 'One or more Section E checks failed!'


if __name__ == '__main__':
    run_isolated_checks()
