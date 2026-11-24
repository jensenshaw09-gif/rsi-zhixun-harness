"""Freeze the M1 configuration from retained real development measurements."""
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import sys

from trainer_harness.dataflow.api import digest
from trainer_harness.runtime._common import digest as value_digest
from trainer_harness.runtime.manifest import build_run_manifest


def build(plan_path, calibration_root, output_dir, config_path):
    plan_path = Path(plan_path).resolve(strict=True)
    if digest(plan_path) != 'd2be921bb0a9009a48163c48760825d40ac1a9203392cfea288c50bdf198fe09':
        raise ValueError('unexpected retained replay plan')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    root = Path(calibration_root).resolve(strict=True)
    tracking_path = root / 'tracking' / 'tracking-calibration.json'
    tracking = json.loads(tracking_path.read_text(encoding='utf-8'))
    if tracking['status'] != 'completed' or tracking['sampled_total']['sampling_errors']:
        raise ValueError('incomplete tracking measurement')
    dims = ('wall_seconds', 'cpu_seconds', 'memory_bytes', 'disk_bytes')
    counts = {'A': 445, 'B': 7032, 'C': 113089}
    task_budgets, estimates = {}, []
    for task in ('A', 'B', 'C'):
        path = root / task / 'calibration.json'
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['status'] != 'completed' or record['sampled_total']['sampling_errors']:
            raise ValueError('incomplete task calibration')
        for key in ('train_result', 'prediction_result'):
            if digest(record[key]) != record[key + '_sha256']:
                raise ValueError('calibration result hash mismatch')
        observed, tail = record['sampled_total'], tracking['sampled_total']
        if any(observed[d] <= 0 or tail[d] <= 0 for d in dims):
            raise ValueError('nonpositive measured bound requires recalibration')
        scale = counts[task] / record['train_rows']
        # These are conservative planning estimates, not measured actuals.
        # Scale round-one totals to the declared full released history, and
        # retain a separate multi-projection tail envelope. The executor/ledger
        # adds its own 1.2 safety factor once to these raw estimates.
        phases = {'train_upper': {d: observed[d] * scale * 3 for d in dims},
                  'evaluation_upper': {d: observed[d] * 6 for d in dims},
                  'reserve_finalize': {d: tail[d] * 4 for d in dims}}
        for values in phases.values():
            for d in ('memory_bytes', 'disk_bytes'):
                values[d] = math.ceil(values[d])
        refs = [{'path': str(path), 'sha256': digest(path)},
                {'path': str(tracking_path), 'sha256': digest(tracking_path)}]
        task_budgets[task] = {'phases': phases, 'measurement_refs': refs, 'bounds_kind': 'raw'}
        estimates.append(phases)
    limits = {'run': {d: sum(sum(p[d] for p in budget.values()) * 1.2 * 10
                             for budget in estimates) for d in dims}}
    gate_path = Path('configs/inner/gates/gate-config.json').resolve(strict=True)
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    code_path = Path(__file__).with_name('replay.py').resolve(strict=True)
    unknown = {'value': None, 'reason': 'not available or not applicable in local M1'}
    ref = lambda version, sha: {'version': version, 'sha256': sha}
    na_ref = {'version': 'not-applicable', 'sha256': unknown}
    policy_ref = ref('m1-fixed-v1', digest(Path(__file__).with_name('planner.py')))
    spec = {'schema_version': 1, 'run_id': 'm1-real-fixed-rule-v1',
            'versions': {'industrial': ref('released-L-v1', digest(plan_path)),
                         'trainer': na_ref, 'harness': ref('replay-v1', digest(code_path)),
                         'experience': na_ref},
            'environment': {'code': ref('replay-v1', digest(code_path)), 'oci_digest': unknown,
                            'python': sys.version, 'numpy': __import__('numpy').__version__,
                            'blas': 'single-thread environment', 'lock_sha256': unknown,
                            'os': platform.platform(), 'architecture': platform.machine()},
            'industrial': {'tasks': {t: {'pack_sha256': unknown, 'input_schema': 'public released JSONL',
                             'initial_checkpoint_sha256': plan['tasks'][t]['initial_checkpoint_sha256'],
                             'scaling': 'original official baseline', 'seed': 42} for t in ('A', 'B', 'C')}},
            'policy': {'policy_bundle': policy_ref, 'tools': policy_ref, 'summary_schema': policy_ref,
                       'gate_config': ref('frozen-gate-v1', digest(gate_path)),
                       'budget_config': ref('raw-measured-envelope-v1', value_digest(task_budgets)),
                       'platform_adapter': ref('local-stub-v1', digest(Path(__file__).resolve().parents[1] / 'runtime' / 'submission.py'))},
            'experience': {'snapshot': na_ref, 'retrieval_config': unknown, 'allowed_versions': unknown,
                           'max_entries': 0},
            'data': {'evidence_level': 'E', 'partitions': 'retained engineering plan',
                     'release_protocol': 'L', 'ordering': 'retained WP01 ordering',
                     'time_constraints': unknown},
            'trainer': {'provider': 'fixed rule; no language model', 'endpoint': unknown, 'model_id': unknown,
                        'model_revision': unknown, 'adapter': unknown, 'sampler': unknown, 'template': unknown,
                        'tokenizer': unknown, 'temperature': unknown, 'top_p': unknown, 'max_tokens': unknown,
                        'request_seed': 42, 'timeout_retry': 'one attempt; no automatic retry'},
            'evaluation': {'metrics': 'A macro F1/accuracy, B minutes RMSE/MAE, C cycles RMSE/MAE/overestimation',
                           'failure_aggregation': 'all started rounds', 'comparison': 'initial checkpoint on same selection',
                           'seeds': [42], 'stop_rule': 'unknown or excess cost blocks progress',
                           'final_sealing': 'dependent EVIDENCE stage'},
            'runtime': {'task_ids': ['A', 'B', 'C'], 'quotas': limits,
                        'started_at': datetime.now(timezone.utc).isoformat(),
                        'capabilities': 'local process and offline tracking',
                        'unknowns': 'official platform and unseen validation unavailable'},
            'reproduction': {'fixed_response_replay': 'fixed rule with real training',
                             'live_repeat': 'not repeated automatically'}}
    config = {'replay_plan': {'path': str(plan_path), 'sha256': digest(plan_path)},
              'output_dir': str(Path(output_dir).resolve()), 'source_root': 'D:/比赛资料/训练包及baseline',
              'python_executable': 'D:/比赛资料/研发/dist/env/Scripts/python.exe',
              'tasks': ['A', 'B', 'C'], 'rounds': 10, 'limits': limits, 'task_budgets': task_budgets,
              'gate_config': gate, 'run_manifest': build_run_manifest(spec)}
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(config, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return {'path': str(path.resolve()), 'sha256': digest(path), 'output_dir': config['output_dir']}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--plan', required=True)
    p.add_argument('--calibration-root', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--config', required=True)
    a = p.parse_args()
    print(json.dumps(build(a.plan, a.calibration_root, a.output_dir, a.config), ensure_ascii=False))
