"""Validated inputs and durable result recovery for real replay rounds.

Only the current release is passed to the executor.  This module deliberately
does not choose new budget bounds: the caller must supply measured, hash-bound
admission and preserve the resulting reservation before invoking a process.
"""
from __future__ import annotations

from pathlib import Path
import json
import math

from trainer_harness.dataflow.api import digest, visible_round
from trainer_harness.evaluation.api import evaluate, gate
from trainer_harness.evaluation.verify import project_released_manifest
from trainer_harness.integration.attempts import recover_or_invoke
from trainer_harness.integration.budget_binding import bind_budget
from trainer_harness.integration.planner import fixed_rule
from trainer_harness.runtime._common import digest as digest_value, stable_id
from trainer_harness.runtime.artifacts import publish, validate
from trainer_harness.runtime.submission import LocalStub, deliver


def prepare_round(plan, plan_path, plan_sha256, task_id, round_id, parent,
                  previous_result=None, planner=fixed_rule, wp06_action=None):
    """Bind the selected parent and released data to a bounded recommendation.

    The recommendation hook receives neither row contents nor paths.  Until a
    later milestone admits a different policy, the returned action must equal
    the predeclared fixed rule; a hook cannot silently alter M1 behavior.
    """
    if digest(plan_path) != plan_sha256:
        raise ValueError('replay plan SHA-256 mismatch')
    visible = visible_round(plan, task_id, round_id)
    if (visible.get('task_id') != task_id or visible.get('round_id') != round_id
            or visible.get('protocol') != 'L'):
        raise ValueError('only the currently released L round is admitted')
    path = Path(parent['path']).resolve(strict=True)
    if digest(path) != parent.get('sha256'):
        raise ValueError('selected parent checkpoint SHA-256 mismatch')
    train = visible['train_manifest']
    if (train.get('task_id') != task_id or train.get('purpose') != 'train'
            or train.get('allowed_train') is not True
            or train.get('allowed_selection') is not False
            or train.get('allowed_final') is not False
            or train.get('label_status') != 'released'
            or type(train.get('released_round')) is not int
            or not 0 <= train['released_round'] <= round_id
            or type(train.get('rows')) is not int or train['rows'] < 1):
        raise ValueError('training manifest is not legal for this release')
    train_path = Path(train['path']).resolve(strict=True)
    if train_path.stat().st_size != train.get('bytes') or digest(train_path) != train.get('sha256'):
        raise ValueError('training manifest bytes do not match')
    selection, provenance = project_released_manifest(
        plan_path, plan_sha256, task_id, round_id, 'selection_manifest')
    if set(train.get('entity_ids', ())) & set(selection.get('entity_ids', ())):
        raise ValueError('training and selection entities overlap')
    observation = {'task_id': task_id, 'round_id': round_id,
                   'released_train_rows': train['rows'],
                   'parent_checkpoint_sha256': parent['sha256']}
    expected = fixed_rule(observation, previous_result)
    recommendation = planner(dict(observation), previous_result)
    if recommendation != expected:
        raise ValueError('M1 requires the predeclared fixed one-epoch rule')
    if wp06_action is not None:
        from trainer_harness.planner import validate_action
        action = validate_action(json.dumps(wp06_action), task_id)
        if action['kind'] != 'train':
            raise ValueError('only a validated training action may create a TrainSpec')
        recommendation = dict(action, policy='wp06-local27b-v1')
    return {'observation': observation, 'recommendation': recommendation,
            'parent': {'path': str(path), 'sha256': parent['sha256']},
            'train_manifest': train, 'selection_manifest': selection,
            'selection_provenance': provenance}


def reserve_and_plan(store, ledger, run_id, episode_id, prepared, config, output_dir, prebound=None):
    """Atomically record admission and TrainSpec before any executor call."""
    observation = prepared['observation']
    round_id = observation['round_id']
    store.begin_round(episode_id, round_id, observation)
    state = store.connection.execute(
        'SELECT state FROM rounds WHERE episode_id=? AND round_id=?',
        (episode_id, round_id)).fetchone()[0]
    event_id = stable_id('evt', ['round_planned', [episode_id, round_id]])
    if state != 'observed':
        row = store.connection.execute('SELECT event_json FROM events WHERE event_id=?',
                                       (event_id,)).fetchone()
        if not row:
            raise ValueError('planned state lacks durable plan event')
        planned = json.loads(row[0])['payload']
        if (planned.get('prepared') != prepared or planned.get('config_sha256') != digest_value(config)
                or planned.get('output_dir') != str(Path(output_dir).resolve())):
            raise ValueError('persisted round plan differs from requested inputs')
        return planned
    with store.transaction():
        remaining = ledger.remaining(run_id, episode_id, round_id)['available']
        bound = prebound or bind_budget(config['phases'], remaining, config['measurement_refs'],
                            bounds_kind=config.get('bounds_kind', 'raw'))
        reservation_id = stable_id('reservation', [run_id, episode_id, round_id])
        estimate = dict(bound['ledger_estimate'], reservation_id=reservation_id)
        reservation = ledger.reserve(run_id, episode_id, round_id, estimate)
        if reservation['status'] != 'reserved':
            raise ValueError('measured budget reservation rejected: ' + str(reservation))
        recommendation = prepared['recommendation']
        candidate_id = stable_id('candidate', [run_id, episode_id, round_id])
        spec = {'schema_version': 1, 'task_id': observation['task_id'],
                'round_id': round_id, 'candidate_id': candidate_id,
                'attempt_id': candidate_id + '-attempt-1',
                'source_root': config['source_root'], 'python_executable': config['python_executable'],
                'parent_checkpoint': prepared['parent']['path'],
                'parent_checkpoint_sha256': prepared['parent']['sha256'],
                'from_baseline': round_id == 1, 'train_manifest': prepared['train_manifest'],
                'selection_manifest': prepared['selection_manifest'],
                'learning_rate_multiplier': recommendation['learning_rate_multiplier'],
                'extra_epochs': recommendation['extra_epochs'], 'batch_size': recommendation['batch_size'],
                'budget': bound['train_process_caps'], 'admission': bound['executor_admission'],
                'deadline_utc': config.get('deadline_utc')}
        planned = {'prepared': prepared, 'reservation_id': reservation_id,
                   'train_spec': spec, 'prediction_budget': bound['evaluation_process_caps'],
                   'output_dir': str(Path(output_dir).resolve()), 'config_sha256': digest_value(config)}
        store.transition(episode_id, round_id, 'planned', planned)
    return planned


def invoke_round_phases(store, ledger, episode_id, planned):
    """Execute one candidate and independent selection predictions once.

    Any uncertain operation stops the caller; a persisted result is reused.
    Settlement, gate, publication, tracking and acknowledgement remain the
    caller's responsibility and must happen before the next release.
    """
    spec = planned['train_spec']
    rid, reservation_id = spec['round_id'], planned['reservation_id']
    root = Path(planned['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    store.transition(episode_id, rid, 'running', {'reservation_id': reservation_id,
                                                   'candidate_id': spec['candidate_id']})
    train = recover_or_invoke(store, episode_id, rid, reservation_id, 'execute',
                              'train', spec, root / 'train')
    def observed(result):
        resources = result.get('resources')
        names = {'wall_seconds': 'wall_seconds', 'cpu_seconds': 'cpu_seconds',
                 'memory_bytes': 'peak_rss_bytes', 'disk_bytes': 'disk_bytes'}
        if not isinstance(resources, dict):
            return None
        values = {key: resources.get(value) for key, value in names.items()}
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or v < 0 for v in values.values()):
            return None
        return values
    training_cost = observed(train['result'])
    if training_cost is not None:
        check = ledger.check_execution(reservation_id, training_cost, 'train_upper')
        if check['fuse']:
            return {'train': train, 'parent_prediction': None, 'candidate_prediction': None}
    prediction_base = {'task_id': spec['task_id'], 'source_root': spec['source_root'],
                       'python_executable': spec['python_executable'],
                       'dataset_manifest': spec['selection_manifest'],
                       'budget': planned['prediction_budget']}
    parent_spec = dict(prediction_base, checkpoint_path=spec['parent_checkpoint'],
                       checkpoint_sha256=spec['parent_checkpoint_sha256'])
    parent = recover_or_invoke(store, episode_id, rid, reservation_id, 'predict',
                               'parent-selection', parent_spec, root / 'parent-prediction')
    candidate = None
    parent_cost = observed(parent['result'])
    phase_ok = False
    remaining = None
    if parent_cost is not None:
        phase_ok = not ledger.check_execution(reservation_id, parent_cost, 'evaluation_upper')['fuse']
        remaining = {k: planned['prediction_budget'][k] - parent_cost[k] for k in parent_cost}
        for k in ('memory_bytes', 'disk_bytes'):
            remaining[k] = math.floor(remaining[k])
    if (train['result'].get('status') == 'completed' and training_cost is not None
            and phase_ok and all(v > 0 for v in remaining.values())):
        candidate_spec = dict(prediction_base, checkpoint_path=train['result']['checkpoint_path'],
                              checkpoint_sha256=train['result']['checkpoint_sha256'], budget=remaining)
        candidate = recover_or_invoke(store, episode_id, rid, reservation_id, 'predict',
                                      'candidate-selection', candidate_spec, root / 'candidate-prediction')
        candidate_cost = observed(candidate['result'])
        if candidate_cost is not None:
            ledger.check_execution(reservation_id,
                                   {k: parent_cost[k] + candidate_cost[k] for k in parent_cost},
                                   'evaluation_upper')
    return {'train': train, 'parent_prediction': parent, 'candidate_prediction': candidate}


def evaluate_round(planned, phases, gate_config, budget_ok):
    """Evaluate the two actual prediction manifests on the same legal data."""
    task = planned['train_spec']['task_id']
    selection = planned['train_spec']['selection_manifest']
    parent_phase = phases['parent_prediction']
    parent = evaluate(task, selection, parent_phase['result']) if parent_phase is not None else {}
    candidate_phase = phases['candidate_prediction']
    candidate = (evaluate(task, selection, candidate_phase['result'])
                 if candidate_phase is not None else {})
    valid = (phases['train']['result'].get('status') == 'completed'
             and not phases['train']['must_keep']
             and parent_phase is not None and not parent_phase['must_keep']
             and candidate_phase is not None and not candidate_phase['must_keep'])
    decision = gate(task, parent, candidate,
                    {'artifact_valid': valid, 'data_legal': True,
                     'selection_legal': True, 'budget_ok': budget_ok is True}, gate_config)
    return {'parent': parent, 'candidate': candidate, 'decision': decision}


def decide_and_acknowledge(store, episode_id, planned, phases, evaluation, publication_root,
                           *, preliminary=False, platform=None):
    """Publish an accepted candidate and durably acknowledge the local choice.

    Ordinarily budget must already be settled without unknown costs. When
    ``preliminary`` is true, a durable, hash-checked preliminary measurement
    must leave the entire finalization reserve available; the caller must
    measure and settle that tail before starting another round. If publication was
    interrupted after the atomic rename, the content-addressed target is
    revalidated rather than retraining or moving it a second time.
    """
    from trainer_harness.runtime.artifacts import canonical as artifact_canonical
    import hashlib

    rid = planned['train_spec']['round_id']
    reservation = store.connection.execute(
        'SELECT status,unknown_json FROM reservations WHERE reservation_id=?',
        (planned['reservation_id'],)).fetchone()
    if not reservation:
        raise ValueError('missing durable reservation')
    if preliminary:
        from trainer_harness.runtime._common import digest as value_digest
        row = store.connection.execute(
            'SELECT event_json,event_sha256 FROM events WHERE event_id=?',
            ('budget-preliminary-' + planned['reservation_id'],)).fetchone()
        if not row or value_digest(json.loads(row[0])) != row[1]:
            raise ValueError('verified preliminary budget record required')
        budget_ok = (reservation['status'] == 'reserved'
                     and json.loads(row[0]).get('adoption_allowed') is True)
    else:
        if reservation['status'] in ('reserved', 'fused'):
            raise ValueError('actual costs must be settled before the round decision')
        budget_ok = reservation['status'] == 'settled' and not json.loads(reservation['unknown_json'] or '{}')
    verdict = dict(evaluation['decision'])
    if not budget_ok:
        verdict.update(decision='keep_current', primary_reason='unsettled_or_unknown_budget')
    artifact = None
    train = phases['train']['result']
    if verdict['decision'] == 'adopt_candidate':
        if train.get('status') != 'completed' or not train.get('artifact_manifest'):
            raise ValueError('adoption requires a real completed candidate')
        candidate = Path(train['checkpoint_path']).parent
        items = []
        for item in train['artifact_manifest']['files']:
            path = Path(item['path'])
            if path.parent != candidate:
                raise ValueError('candidate artifact escapes staging directory')
            items.append({'path': path.name, 'bytes': item['bytes'], 'sha256': item['sha256']})
        manifest = {'schema_version': 1, 'files': items}
        manifest_sha = hashlib.sha256(artifact_canonical(manifest)).hexdigest()
        root = Path(publication_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        target = root / manifest_sha
        if target.exists():
            checked = validate(str(target), manifest)
            if checked['manifest_sha256'] != manifest_sha:
                raise ValueError('recovered publication differs from candidate')
        else:
            publish(str(candidate), str(root), manifest)
        checkpoint = target / Path(train['checkpoint_path']).name
        artifact = {'path': str(target), 'manifest_sha256': manifest_sha,
                    'checkpoint_path': str(checkpoint),
                    'checkpoint_sha256': train['checkpoint_sha256']}
    payload = {'parent': evaluation['parent'], 'candidate': evaluation['candidate'],
               'gate': verdict, 'reservation_id': planned['reservation_id']}
    store.transition(episode_id, rid, 'evaluated', payload)
    submission = store.decide(episode_id, rid, verdict, artifact)
    if submission['status'] == 'active':
        return submission
    if submission['status'] != 'proposed':
        raise ValueError('submission outcome uncertain; reconcile before any further round')
    return deliver(store, platform or LocalStub(), submission['submission_id'])
