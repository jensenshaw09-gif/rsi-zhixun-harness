"""One bounded, real round-one development calibration per task and operation.

This output is not a main replay result. Exclusive intent records prevent a
possibly launched calibration operation from being silently repeated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from trainer_harness.dataflow.api import digest
from trainer_harness.executor.api import execute, predict
from trainer_harness.integration.attempts import LifecycleBuffer
from trainer_harness.integration.measurement import RoundMeasurement
from trainer_harness.integration.rounds import prepare_round


def _write_once(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        import os
        os.fsync(stream.fileno())


def calibrate(plan_path, plan_sha256, task, output, source_root, python_executable):
    plan_path = Path(plan_path).resolve(strict=True)
    if digest(plan_path) != plan_sha256:
        raise ValueError('calibration plan SHA mismatch')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    initial = {'path': plan['tasks'][task]['initial_checkpoint'],
               'sha256': plan['tasks'][task]['initial_checkpoint_sha256']}
    prepared = prepare_round(plan, str(plan_path), plan_sha256, task, 1, initial)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / 'calibration.json'
    intent_path = out / 'intent.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    if intent_path.exists():
        raise ValueError('calibration intent already exists; reconcile before any retry')
    caps = {'wall_seconds': 600, 'cpu_seconds': 600, 'memory_bytes': 4 * 1024**3,
            'disk_bytes': 2 * 1024**3}
    admission = {'development_calibration': True, 'safety_factor': 1.2,
                 'train_upper': caps, 'evaluation_upper': caps, 'reserve_finalize': caps,
                 'remaining': {k: 3 * v for k, v in caps.items()}}
    spec = {'schema_version': 1, 'task_id': task, 'round_id': 1,
            'candidate_id': 'development-calibration-' + task,
            'attempt_id': 'development-calibration-' + task + '-1',
            'source_root': source_root, 'python_executable': python_executable,
            'parent_checkpoint': initial['path'], 'parent_checkpoint_sha256': initial['sha256'],
            'from_baseline': True, 'train_manifest': prepared['train_manifest'],
            'selection_manifest': prepared['selection_manifest'],
            'learning_rate_multiplier': prepared['recommendation']['learning_rate_multiplier'],
            'extra_epochs': 1, 'batch_size': prepared['recommendation']['batch_size'],
            'budget': caps, 'admission': admission}
    pred_spec = {'task_id': task, 'source_root': source_root, 'python_executable': python_executable,
                 'dataset_manifest': prepared['selection_manifest'], 'budget': caps,
                 'checkpoint_path': initial['path'], 'checkpoint_sha256': initial['sha256']}
    _write_once(intent_path, {'schema_version': 1, 'kind': 'development_calibration',
                             'plan_sha256': plan_sha256, 'train_spec': spec,
                             'prediction_spec': pred_spec,
                             'limits': 'finite local development caps; no main-run result'})
    monitor = RoundMeasurement(out)
    try:
        train_events, prediction_events = LifecycleBuffer(), LifecycleBuffer()
        training = execute(spec, str(out / 'train'), event_callback=train_events)
        _write_once(out / 'train-result.json', {'result': training, 'events': train_events.events,
                                                'dropped': train_events.dropped})
        if training.get('status') != 'completed':
            raise ValueError('development training failed; retained result requires investigation')
        prediction = predict(pred_spec, str(out / 'prediction'), event_callback=prediction_events)
        _write_once(out / 'prediction-result.json', {'result': prediction, 'events': prediction_events.events,
                                                     'dropped': prediction_events.dropped})
        if prediction.get('status') != 'completed':
            raise ValueError('development prediction failed; retained result requires investigation')
    finally:
        measured = monitor.finish()
    result = {'schema_version': 1, 'status': 'completed', 'kind': 'development_calibration',
              'task_id': task, 'train_rows': prepared['train_manifest']['rows'],
              'selection_rows': prepared['selection_manifest']['rows'],
              'train_result': str(out / 'train-result.json'),
              'train_result_sha256': digest(out / 'train-result.json'),
              'prediction_result': str(out / 'prediction-result.json'),
              'prediction_result_sha256': digest(out / 'prediction-result.json'),
              'sampled_total': measured,
              'coverage': 'local coordinator and sampled descendants; no official-platform accounting',
              'main_replay': False}
    _write_once(result_path, result)
    return result


def calibrate_tracking(output, calibration_root):
    """Measure offline projection using actual retained calibration events."""
    from trainer_harness.runtime.store import RunStore
    from trainer_harness.tracking.offline import OfflineTracker

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    result_path, intent = root / 'tracking-calibration.json', root / 'intent.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    if intent.exists():
        raise ValueError('tracking calibration intent exists; reconcile before retry')
    source = Path(calibration_root).resolve(strict=True) / 'train-result.json'
    source_hash = digest(source)
    retained = json.loads(source.read_text(encoding='utf-8'))
    _write_once(intent, {'schema_version': 1, 'source': str(source), 'sha256': source_hash,
                         'kind': 'offline_projection_calibration'})
    measurement = RoundMeasurement(root)
    store = None
    try:
        store = RunStore(str(root / 'calibration.sqlite'))
        store.start_run({'schema_version': 1, 'run_id': 'tracking-development'})
        for index, event in enumerate(retained['events']):
            store.append_event({'event_id': 'actual-calibration-' + str(index),
                                'type': 'calibration_lifecycle', 'episode_id': 'development',
                                'payload': event})
        tracker = OfflineTracker(str(root / 'swanlab'), store)
        projection = tracker.finish()
        if projection['status'] != 'projected':
            raise ValueError('offline tracking calibration failed')
    finally:
        if store is not None:
            store.close()
        observed = measurement.finish()
    result = {'schema_version': 1, 'status': 'completed', 'kind': 'offline_projection_calibration',
              'source_sha256': source_hash, 'projection': projection, 'sampled_total': observed,
              'main_replay': False,
              'coverage': 'local coordinator and sampled offline tracking subprocesses; '
                          'final calibration record is outside the measurement endpoint'}
    _write_once(result_path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan')
    parser.add_argument('--sha256')
    parser.add_argument('--task', choices=('A', 'B', 'C'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--source-root')
    parser.add_argument('--python')
    parser.add_argument('--tracking-source')
    args = parser.parse_args()
    if args.tracking_source:
        result = calibrate_tracking(args.output, args.tracking_source)
    else:
        if not all((args.plan, args.sha256, args.task, args.source_root, args.python)):
            parser.error('plan, sha256, task, source-root and python are required')
        result = calibrate(args.plan, args.sha256, args.task, args.output,
                           args.source_root, args.python)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
