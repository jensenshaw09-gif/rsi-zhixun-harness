"""Run a constrained continuation through the original baseline trainer."""
import math
import os
from pathlib import Path
import json

from .ab_training import A_WEIGHTED_CE, B_L2, BASELINE
from .checkpoint import BASELINES, inspect, sha256, validate_lineage

PACKS = {'A': 'cpu-a-guide-20261110-v1', 'B': 'cpu-b-rul-20261110-v1', 'C': 'cpu-c-guide-20261110-v1'}
PLAIN_CHECKPOINT = "contest.cpu-mlp.v1"


def _manifest(manifest):
    if not isinstance(manifest, dict) or not isinstance(manifest.get('path'), str) or type(manifest.get('rows')) is not int or manifest['rows'] <= 0:
        raise ValueError('invalid dataset manifest')
    path = Path(manifest['path']).resolve(strict=True)
    if sha256(path) != manifest.get('sha256') or sum(1 for _ in path.open('rb')) != manifest['rows']:
        raise ValueError('dataset manifest mismatch')
    return path


def run(spec, output_dir, runner, event_callback=None):
    result = {'status': 'failed', 'task_id': spec.get('task_id'), 'candidate_id': spec.get('candidate_id'), 'attempt_id': spec.get('attempt_id'), 'parent_checkpoint_sha256': spec.get('parent_checkpoint_sha256'), 'checkpoint_path': None, 'checkpoint_sha256': None, 'initial_epochs': None, 'initial_steps': None, 'final_epochs': None, 'final_steps': None, 'artifact_manifest': None, 'resources': None, 'error': None, 'command': None, 'exit_code': None}
    parent = None
    try:
        task = spec['task_id']
        if task not in PACKS or spec.get('schema_version') != 1 or type(spec.get('from_baseline')) is not bool:
            raise ValueError('invalid task or explicit continuation mode')
        for key in ('candidate_id', 'attempt_id'):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError('invalid ' + key)
        if type(spec.get('round_id')) is not int or spec['round_id'] < 1:
            raise ValueError('invalid round_id')
        policy = spec.get("training_policy", BASELINE)
        if policy not in (BASELINE, A_WEIGHTED_CE, B_L2):
            raise ValueError("unknown training policy")
        if policy == A_WEIGHTED_CE and (task != "A" or spec["round_id"] > 6):
            raise ValueError("weighted cross entropy is available for A rounds 1–6")
        if policy == B_L2 and task != "B":
            raise ValueError("L2 training policy requires B")
        residual_requested = spec.get("c_residual", False)
        if type(residual_requested) is not bool or (residual_requested and task != "C"):
            raise ValueError("C residual training requires an explicit C policy")
        if type(spec.get('extra_epochs')) is not int or spec['extra_epochs'] not in (1, 3, 5):
            raise ValueError('invalid extra_epochs')
        if isinstance(spec.get('learning_rate_multiplier'), bool) or spec.get('learning_rate_multiplier') not in (0.1, 0.3, 1):
            raise ValueError('invalid learning rate multiplier')
        if type(spec.get('batch_size')) is not int or spec['batch_size'] not in ((128, 256) if task == 'C' else (64, 128)):
            raise ValueError('invalid batch size')
        if not isinstance(spec.get('budget'), dict) or not isinstance(spec.get('python_executable'), str):
            raise ValueError('invalid runner configuration')
        parent = Path(spec['parent_checkpoint']).resolve(strict=True)
        initial = inspect(parent, task)
        if initial['sha256'] != spec.get('parent_checkpoint_sha256'):
            raise ValueError('parent hash mismatch')
        # Mode identifies the round, not the bytes: a rejected first candidate
        # legitimately leaves the official checkpoint selected for round two.
        if spec['from_baseline'] != (spec['round_id'] == 1):
            raise ValueError('continuation mode does not match parent')
        if spec['from_baseline'] and initial['sha256'] != BASELINES[task]:
            raise ValueError('first round requires the official baseline')
        result.update(initial_epochs=initial['epochs'], initial_steps=initial['steps'])
        train, selection = _manifest(spec['train_manifest']), _manifest(spec['selection_manifest'])
        source = Path(spec['source_root']).resolve(strict=True)
        pack = source if (source / 'baselines' / 'train.py').is_file() else source / PACKS[task]
        if not (pack / 'baselines' / 'train.py').is_file():
            raise ValueError('baseline trainer missing')
        out = Path(output_dir).absolute()
        if out == parent or out in parent.parents or out.exists() or out.is_symlink():
            raise ValueError('output must be a unique directory outside parent')
        out.mkdir(parents=True, exist_ok=False)
        dest = out / 'candidate'
        lr = (0.002 if task == 'C' else 0.003) * spec['learning_rate_multiplier']
        residual_parent = task == "C" and initial["metadata"]["format"] != PLAIN_CHECKPOINT
        use_residual = residual_requested or residual_parent
        if use_residual:
            trainer = "trainer_harness.executor.c_residual"
        elif policy != BASELINE:
            trainer = "trainer_harness.executor.ab_training"
        elif spec.get("cached_cmapss_paths") is True:
            trainer = "trainer_harness.executor.cmapss_features"
        else:
            trainer = "baselines.train"
        command = [spec['python_executable'], '-B', '-m', trainer, '--profile', task, '--train', str(train), '--validation', str(selection), '--output', str(dest), '--from-baseline' if spec['from_baseline'] else '--resume', str(parent), '--epochs', str(spec['extra_epochs']), '--learning-rate', str(lr), '--batch-size', str(spec['batch_size']), '--stage-id', str(spec['candidate_id'])]
        if policy != BASELINE:
            command.extend(("--training-policy", policy))
        result['command'] = command
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', BASELINE_CPU_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        process = runner(command, cwd=str(pack), env=env, budget=spec['budget'], output_dir=str(out), stdin_path=None, event_callback=event_callback)
        result['resources'] = process.get('resources')
        result['exit_code'] = process.get('exit_code')
        if process.get('status') != 'completed' or process.get('exit_code') != 0:
            result['status'] = 'budget_exceeded' if process.get('status') == 'budget_exceeded' else 'failed'
            raise ValueError('runner failed: ' + str(process.get('error')))
        if sha256(parent) != initial['sha256']:
            raise ValueError('parent changed during execution')
        checkpoint = dest / 'checkpoint.npz'
        final = inspect(checkpoint, task)
        steps = spec['extra_epochs'] * math.ceil(spec['train_manifest']['rows'] / spec['batch_size'])
        validate_lineage(initial, final, spec['extra_epochs'], steps)
        report_path = dest / 'training.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if (report.get('parent_checkpoint_sha256') != 'sha256:' + initial['sha256'] or report.get('checkpoint_sha256') != 'sha256:' + final['sha256'] or report.get('train_sha256') != 'sha256:' + spec['train_manifest']['sha256'] or report.get('validation_sha256') != 'sha256:' + spec['selection_manifest']['sha256'] or report.get('train_rows') != spec['train_manifest']['rows'] or report.get('learning_rate') != lr or report.get('batch_size') != spec['batch_size'] or any(report.get(k) != v for k, v in {'initial_epochs': initial['epochs'], 'initial_steps': initial['steps'], 'final_epochs': final['epochs'], 'final_steps': final['steps']}.items())):
            raise ValueError('training report mismatch')
        if policy != BASELINE:
            evidence = report.get("training_policy")
            allowed = (A_WEIGHTED_CE, BASELINE) if policy == A_WEIGHTED_CE else (B_L2,)
            if (not isinstance(evidence, dict) or evidence.get("requested") != policy
                    or evidence.get("applied") not in allowed):
                raise ValueError("training policy report mismatch")
            result["training_policy"] = evidence
        if use_residual:
            if final["metadata"]["format"] == PLAIN_CHECKPOINT:
                raise ValueError("C residual trainer returned a plain checkpoint")
            if not residual_parent:
                migration = report.get("migration")
                if (not isinstance(migration, dict) or migration.get("inherited_state_exact") is not True
                        or migration.get("parent_checkpoint_sha256") != "sha256:" + initial["sha256"]
                        or type(migration.get("initial_prediction_max_difference")) not in (int, float)
                        or migration["initial_prediction_max_difference"] != 0
                        or migration.get("normalizer_train_sha256") != "sha256:" + spec["train_manifest"]["sha256"]):
                    raise ValueError("C residual migration proof mismatch")
        result.update(status='completed', checkpoint_path=str(checkpoint), checkpoint_sha256=final['sha256'], final_epochs=final['epochs'], final_steps=final['steps'], artifact_manifest={'schema_version': 1, 'files': [{'path': str(p), 'sha256': sha256(p), 'bytes': p.stat().st_size} for p in (checkpoint, report_path, dest / 'history.jsonl')]})
    except Exception as exc:
        result['error'] = str(exc)
    finally:
        if parent is not None:
            try:
                unchanged = parent.is_file() and spec.get('parent_checkpoint_sha256') == sha256(parent)
            except OSError:
                unchanged = False
            if not unchanged:
                result.update(status='failed', checkpoint_path=None, checkpoint_sha256=None, artifact_manifest=None, error='parent checkpoint changed or unavailable')
    return result
