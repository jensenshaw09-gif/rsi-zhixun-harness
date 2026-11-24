"""Public real replay coordinator.  SQLite is the authoritative journal."""
from __future__ import annotations

import json
from pathlib import Path

from trainer_harness.dataflow.api import digest
from trainer_harness.integration.aggregation import aggregate
from trainer_harness.integration.measurement import RoundMeasurement
from trainer_harness.integration.rounds import (prepare_round, reserve_and_plan,
    invoke_round_phases, evaluate_round, decide_and_acknowledge)
from trainer_harness.runtime._common import digest as value_digest, stable_id
from trainer_harness.runtime.budget import BudgetLedger
from trainer_harness.runtime.manifest import validate_run_manifest
from trainer_harness.runtime.store import RunStore
from trainer_harness.runtime.submission import LocalStub, deliver
from trainer_harness.tracking.offline import OfflineTracker

_DIMS = ('wall_seconds', 'cpu_seconds', 'memory_bytes', 'disk_bytes')
_COVERAGE = ('Sampled local coordinator and descendant processes; elapsed wall '
             'includes their work; CPU is sampled per process and may miss short-lived '
             'descendants; RSS is sampled simultaneous peak; disk is peak apparent '
             'output-root growth. Excludes accounting writes after the final sample, '
             'filesystem allocation/metadata and external writes; not platform usage.')


def _actual(snapshot):
    amounts = {d: snapshot[d] for d in _DIMS}
    unknown = ({d: {'reason': 'resource sampling error: ' + ','.join(snapshot['sampling_errors']),
                    'upper_bound': None} for d in _DIMS if d != 'wall_seconds'}
               if snapshot['sampling_errors'] else {})
    return ({'amounts': amounts, 'measurement_coverage': {d: _COVERAGE for d in _DIMS},
             'raw_units': {d: ('seconds' if d.endswith('seconds') else 'bytes') for d in _DIMS}}, unknown)


def _event(store, kind, episode, round_id, payload):
    store.append_event({'event_id': stable_id('replay', [kind, episode, round_id]),
                        'type': kind, 'episode_id': episode, 'round_id': round_id,
                        'payload': payload})


def _previous(store, episode, round_id):
    if round_id == 1:
        return None
    row = store.connection.execute('SELECT decision_json FROM decisions WHERE episode_id=? AND round_id=?',
                                   (episode, round_id - 1)).fetchone()
    if not row:
        raise ValueError('previous acknowledged decision missing')
    decision = json.loads(row[0])
    return {'round_id': round_id - 1, 'decision': decision['decision'],
            'reason': decision['primary_reason']}


def _admission_keep(store, episode, rid, reason, parent_metrics=None):
    """Record a rejected admission through the ordinary local keep/ack path."""
    store.transition(episode, rid, 'planned', {'admission_rejected': reason})
    store.transition(episode, rid, 'running', {'launched': False})
    verdict = {'decision': 'keep_current', 'primary_reason': 'admission_rejected', 'detail': reason}
    store.transition(episode, rid, 'evaluated', {'gate': verdict, 'parent': parent_metrics, 'candidate': None})
    submission = store.decide(episode, rid, verdict, None)
    return deliver(store, LocalStub(), submission['submission_id'])


def _summary(store, episodes, policy=None):
    result = {}
    for task, episode in episodes.items():
        rows, static = [], []
        first = None
        for rid in range(1, 11):
            key = stable_id('evt', ['round_evaluated', [episode, rid]])
            row = store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (key,)).fetchone()
            if not row:
                continue
            event = json.loads(row[0])
            if value_digest(event) != row[1]:
                raise ValueError('evaluation event hash mismatch')
            payload = event['payload']
            parent, candidate, gate = payload.get('parent'), payload.get('candidate'), payload['gate']
            if rid == 1 and isinstance(parent, dict) and parent.get('status') == 'ok':
                first = parent
            selected = candidate if gate.get('decision') == 'adopt_candidate' else parent
            failed = not isinstance(selected, dict) or selected.get('status') != 'ok'
            operations = (('execute', 'train'), ('predict', 'parent-selection'), ('predict', 'candidate-selection'))
            if policy == 'wp07-experiment-v1':
                model_row = store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',
                    (stable_id('wp06-model',[episode,rid]),)).fetchone()
                if model_row:
                    model_event=json.loads(model_row[0])
                    if value_digest(model_event)!=model_row[1]: raise ValueError('model event hash mismatch')
                    if model_event.get('action',{}).get('kind')=='keep':
                        operations=(('predict','keep-parent-selection'),)
            for operation, operation_id in operations:
                prefix = 'integration-attempt-' + value_digest([episode, rid, operation, operation_id])
                attempt = store.connection.execute('SELECT event_json FROM events WHERE event_id=?',
                                                   (prefix + '-result',)).fetchone()
                if not attempt or json.loads(attempt[0])['result'].get('status') != 'completed':
                    failed = True
            rows.append({'selected': selected, 'failed': failed})
            static.append({'selected': first if first and isinstance(parent, dict)
                           and first['selection_sha256'] == parent.get('selection_sha256') else None,
                           'failed': failed})
        chosen, reference = aggregate(task, rows), aggregate(task, static)
        primary = 'macro_f1' if task == 'A' else 'rmse'
        comparison = {'status': 'incomplete', 'effect_goal': 'pending', 'primary_metric': primary}
        if chosen['complete'] and reference['complete']:
            observed = chosen['equal_round'][primary]
            baseline = reference['equal_round'][primary]
            below = observed < baseline if task == 'A' else observed > baseline
            comparison.update(status='below_static' if below else 'at_or_above_static',
                              selected=observed, static=baseline,
                              effect_goal='pending' if below else 'pending_independent_check')
        result[task] = {'selected': chosen, 'static_initial_checkpoint': reference,
                        'comparison': comparison}
    return result


def _reconcile_running_evidence(store, root, episode, rid, plan_ref):
    """Preserve interrupted outputs; never select a recovered candidate."""
    import os
    from trainer_harness.runtime.artifacts import validate, canonical as artifact_canonical
    from trainer_harness.runtime._common import canonical
    db = store.connection
    key = stable_id('evt', ['round_planned', [episode, rid]])
    row = db.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (key,)).fetchone()
    if not row:
        raise ValueError('missing durable round plan')
    event = json.loads(row[0])
    if value_digest(event) != row[1]:
        raise ValueError('round plan digest mismatch')
    planned = event['payload']; spec = planned['train_spec']
    expected_root = Path(root).resolve(strict=True)
    attempt_root = Path(planned['output_dir']).resolve(strict=False)
    if expected_root not in attempt_root.parents or any(p.is_symlink() for p in [attempt_root, attempt_root / 'train']):
        raise ValueError('attempt path outside this run or symbolic link')
    prefix = 'integration-attempt-' + value_digest([episode, rid, 'execute', 'train'])
    intent_row = db.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (prefix+'-intent',)).fetchone()
    result_row = db.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (prefix+'-result',)).fetchone()
    if not intent_row:
        raise ValueError('missing train intent; no safe recovery')
    intent = json.loads(intent_row[0])
    if value_digest(intent) != intent_row[1] or intent['spec'] != spec or Path(intent['output_dir']).resolve() != attempt_root / 'train':
        raise ValueError('train intent does not bind to plan')
    if not result_row:
        source = attempt_root / 'train'
        quarantine = expected_root / 'quarantine' / (value_digest([episode, rid, 'training']) + '-training')
        quarantine.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            if quarantine.exists(): raise ValueError('quarantine collision')
            os.rename(source, quarantine)
        if not quarantine.exists():
            raise ValueError('missing interrupted attempt output')
        store.append_event({'event_id':stable_id('replay-quarantine',[episode,rid,'training']),
                            'type':'replay_quarantine','episode_id':episode,'round_id':rid,
                            'payload':{'path':str(quarantine),'reason':'training_result_missing',
                                       'cost':'unknown; reservation retained'}})
        return
    result_event = json.loads(result_row[0])
    if value_digest(result_event) != result_row[1]: raise ValueError('train result digest mismatch')
    result = result_event['result']
    published = expected_root / 'published'
    if not published.exists(): return
    for path in published.iterdir():
        if not path.is_dir() or path.is_symlink(): raise ValueError('invalid publication path')
        if db.execute('SELECT 1 FROM artifacts WHERE path=?',(str(path.resolve()),)).fetchone(): continue
        try:
            manifest = json.loads((path / '.publication.json').read_text(encoding='utf-8'))
            checked = validate(str(path), manifest)
            files = [{'path':Path(i['path']).name,'bytes':i['bytes'],'sha256':i['sha256']} for i in result.get('artifact_manifest',{}).get('files',[])]
            from trainer_harness.dataflow.api import visible_round
            from trainer_harness.evaluation.verify import project_released_manifest
            replay_plan = json.loads(Path(plan_ref['path']).read_text(encoding='utf-8'))
            released = visible_round(replay_plan, spec['task_id'], rid)
            projected, _ = project_released_manifest(plan_ref['path'], plan_ref['sha256'], spec['task_id'], rid, 'selection_manifest')
            if (result.get('status') != 'completed' or result.get('exit_code') != 0 or
                released['train_manifest'] != spec['train_manifest'] or
                projected != spec['selection_manifest'] or
                planned['prepared']['train_manifest'] != spec['train_manifest'] or
                planned['prepared']['selection_manifest'] != spec['selection_manifest'] or
                result.get('candidate_id') != spec['candidate_id'] or result.get('attempt_id') != spec['attempt_id'] or
                spec['parent_checkpoint_sha256'] != store.active_checkpoint(episode)['sha256'] or
                digest(spec['parent_checkpoint']) != spec['parent_checkpoint_sha256'] or
                digest(spec['train_manifest']['path']) != spec['train_manifest']['sha256'] or
                digest(spec['selection_manifest']['path']) != spec['selection_manifest']['sha256'] or
                digest(plan_ref['path']) != plan_ref['sha256'] or
                planned['prepared']['parent']['sha256'] != spec['parent_checkpoint_sha256'] or
                manifest != {'schema_version':1,'files':files} or path.name != checked['manifest_sha256']):
                raise ValueError('orphan publication lacks verified input/result binding; manual quarantine required')
            checkpoint = path / Path(result['checkpoint_path']).name
            if digest(checkpoint) != result['checkpoint_sha256']: raise ValueError('orphan checkpoint mismatch')
            artifact = {'path':str(path.resolve()),'manifest_sha256':checked['manifest_sha256'],
                        'checkpoint_path':str(checkpoint.resolve()),'checkpoint_sha256':result['checkpoint_sha256']}
            with store.transaction():
                db.execute('INSERT INTO artifacts VALUES (?,?,?,?,?)',(checked['manifest_sha256'],str(path.resolve()),canonical(manifest),checked['manifest_sha256'],canonical(artifact)))
                store.append_event({'event_id':stable_id('replay-orphan-registered',[episode,rid,checked['manifest_sha256']]),
                                    'type':'replay_orphan_registered','episode_id':episode,'round_id':rid,
                                    'payload':{'artifact':artifact,'selected':False,'cost':'unknown; reservation retained'}})
        except (ValueError, OSError, KeyError, TypeError) as exc:
            quarantine = expected_root / 'quarantine' / ('orphan-' + path.name)
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            if quarantine.exists(): raise ValueError('orphan quarantine collision')
            os.rename(path, quarantine)
            store.append_event({'event_id':stable_id('replay-quarantine',[episode,rid,path.name]),
                                'type':'replay_quarantine','episode_id':episode,'round_id':rid,
                                'payload':{'path':str(quarantine),'reason':str(exc),
                                           'cost':'unknown; reservation retained'}})



def run_replay(config):
    """Run in release order, refusing to repeat a possibly executed operation.

    Each task configuration supplies hash-bound measured phase envelopes and
    the run manifest freezes the plan, limits, policy and environment. An
    unfinished round whose measurement interval was interrupted is stopped for
    reconciliation; it is never guessed to be free or launched again.
    """
    plan_ref = config['replay_plan']
    plan_path = Path(plan_ref['path']).resolve(strict=True)
    if digest(plan_path) != plan_ref['sha256']:
        raise ValueError('replay plan SHA-256 mismatch')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    manifest = validate_run_manifest(config['run_manifest'])
    if manifest['data']['evidence_level'] != 'E':
        raise ValueError('M1 requires engineering evidence E')
    tasks = config.get('tasks', ['A', 'B', 'C'])
    if not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks) or any(t not in ('A', 'B', 'C') for t in tasks):
        raise ValueError('invalid ordered task selection')
    count = config.get('rounds', 10)
    if type(count) is not int or not 1 <= count <= 10:
        raise ValueError('invalid round count')
    root = Path(config['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    setup_monitor = RoundMeasurement(root)
    store = RunStore(str(root / 'run.sqlite'))
    episodes = {}
    development = None
    try:
        run = store.start_run(manifest)
        # Freeze all inputs affecting replay, including the output location.
        _event(store, 'replay_configuration', run, 0,
               {'config_sha256': value_digest(config), 'plan_sha256': plan_ref['sha256'],
                'output_dir': str(root)})
        ledger = BudgetLedger(store, config['limits'])
        tracker = OfflineTracker(str(root / 'swanlab'), store)
        development = None
        if config.get('wp07'):
            from trainer_harness.integration.wp07_budget import DevelopmentLedger
            development=DevelopmentLedger(config['wp07']['ledger_path'],config['wp07']['comparison'])
        platform = LocalStub(receipt_dir=root / 'local-receipts')
        for task in tasks:
            initial = {'path': plan['tasks'][task]['initial_checkpoint'],
                       'sha256': plan['tasks'][task]['initial_checkpoint_sha256']}
            if digest(initial['path']) != initial['sha256']:
                raise ValueError('official initial checkpoint hash mismatch')
            episode = store.start_episode(run, task, initial)
            episodes[task] = episode
            for rid in range(1, count + 1):
                row = store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?',
                                               (episode, rid)).fetchone()
                if row:
                    reservation_row = store.connection.execute('SELECT reservation_id,status,unknown_json,estimate_json FROM reservations WHERE episode_id=? AND round_id=?', (episode, rid)).fetchone()
                    if reservation_row and reservation_row['status'] in ('reserved','fused') and not reservation_row['unknown_json']:
                        unknown = {d:{'reason':'interrupted coordinator measurement','upper_bound':None} for d in json.loads(reservation_row['estimate_json'])['amounts']}
                        with store.transaction():
                            store.connection.execute('UPDATE reservations SET unknown_json=? WHERE reservation_id=?', (json.dumps(unknown,sort_keys=True,separators=(",",":")),reservation_row['reservation_id']))
                            store.append_event({'event_id':'replay-unknown-'+reservation_row['reservation_id'],'type':'replay_unknown_cost','episode_id':episode,'round_id':rid,'unknown':unknown,'reservation_retained':True})
                if row and row[0] == 'submitted':
                    reservation = store.connection.execute('SELECT status FROM reservations WHERE episode_id=? AND round_id=?',
                                                           (episode, rid)).fetchone()
                    if not reservation or reservation[0] != 'settled':
                        raise ValueError('acknowledged round has no complete successful settlement; reconciliation required')
                    continue
                if row:
                    # An interrupted measurement cannot be reconstructed from phase
                    # samples: preserve its unknown cost and never relaunch. A fully
                    # settled durable decision can, however, continue its outbox.
                    from trainer_harness.runtime.recovery import reconcile
                    if row[0] == 'running':
                        _reconcile_running_evidence(store, root, episode, rid, plan_ref)
                    published = root / 'published'
                    recovery = reconcile(store, str(published) if published.exists() else None, platform)
                    if recovery['status'] != 'ok':
                        raise ValueError('recovery integrity or artifact validation failed')
                    reservation = store.connection.execute(
                        'SELECT status,unknown_json FROM reservations WHERE episode_id=? AND round_id=?',
                        (episode, rid)).fetchone()
                    state_after = store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (episode, rid)).fetchone()[0]
                    if state_after == 'submitted':
                        raise ValueError('decision acknowledged; interrupted cost remains unknown; next release blocked')
                    pending = [p for p in store.pending_submissions()
                               if p['payload']['episode_id'] == episode and p['payload']['round_id'] == rid]
                    if len(pending) != 1:
                        raise ValueError('interrupted round has no unique pending decision; reconciliation required')
                    item = pending[0]
                    if item['status'] == 'proposed':
                        outcome = deliver(store, platform, item['submission_id'])
                        if outcome.get('status') != 'active':
                            raise ValueError('recovered decision not acknowledged')
                        if reservation and reservation['status'] == 'settled' and not json.loads(reservation['unknown_json'] or '{}'):
                            continue
                        raise ValueError('decision acknowledged; interrupted cost remains unknown; next release blocked')
                    if item['status'] == 'active':
                        raise ValueError('decision acknowledged; interrupted cost remains unknown; next release blocked')
                    raise ValueError('submission outcome uncertain or rejected; query platform before continuing')
                monitor, setup_monitor = (setup_monitor, None) if setup_monitor is not None else (RoundMeasurement(root), None)
                try:
                    prepared = prepare_round(plan, str(plan_path), plan_ref['sha256'], task, rid,
                                             store.active_checkpoint(episode), _previous(store, episode, rid))
                    phase_config = dict(config['task_budgets'][task], source_root=config['source_root'],
                                        python_executable=config['python_executable'])
                    if config.get('policy') in ('wp06-local27b-v1', 'wp06-cloud27b-v1', 'wp07-experiment-v1'):
                        phase_config.update(model_limits=config['model_limits'],model_config=config['model_config'])
                    development_id=None
                    if development:
                        phase_config['wp07']=config['wp07']
                        phase_config['deadline_utc']=development.db.execute('SELECT deadline_utc FROM configuration WHERE id=1').fetchone()[0]
                        development_id='industrial:'+run+':'+task+':'+str(rid)
                        cap=config['wp07']['comparison']['budgets']['industrial']['per_round_reservation'][task]
                        development.reserve(development_id,'industrial',{'cpu_seconds':cap['cpu_seconds'],'disk_bytes':cap['disk_bytes'],'peak_memory_bytes':config['wp07']['comparison']['budgets']['industrial']['peak_memory_bytes']},{'run_id':run,'task':task,'round':rid,'wall_bound_seconds':cap['wall_seconds']+1260})
                    prebound = None
                    diagnostic_phases = {}
                    if config.get('policy') in ('wp06-local27b-v1', 'wp06-cloud27b-v1', 'wp07-experiment-v1'):
                        from trainer_harness.integration.wp06_planning import preplan
                        proposal, diagnostic_phases, prebound = preplan(
                            store, ledger, run, episode, task, rid, prepared, phase_config, root, plan_ref, initial)
                        if proposal['action']['kind'] == 'keep':
                            parent_metrics = None
                            if development:
                                from trainer_harness.integration.attempts import invoke_once
                                from trainer_harness.evaluation.api import evaluate
                                selection_spec={'task_id':task,'source_root':config['source_root'],'python_executable':config['python_executable'],
                                    'dataset_manifest':prepared['selection_manifest'],'checkpoint_path':prepared['parent']['path'],
                                    'checkpoint_sha256':prepared['parent']['sha256'],'budget':prebound['evaluation_process_caps']}
                                selected=invoke_once(store,episode,rid,stable_id('reservation',[run,episode,rid]),'predict','keep-parent-selection',selection_spec,root/'rounds'/task/('%02d' % rid)/'keep-prediction')
                                diagnostic_phases['keep_selection']=selected
                                if selected['result'].get('status')!='completed' or selected['must_keep']:raise ValueError('keep selection prediction failed; stop')
                                parent_metrics=evaluate(task,prepared['selection_manifest'],selected['result'])
                                if parent_metrics.get('status')!='ok':raise ValueError('keep selection metric unavailable')
                            outcome = _admission_keep(store, episode, rid, 'model_' + proposal['status'],parent_metrics)
                            if outcome.get('status') != 'active': raise ValueError('keep acknowledgement failed')
                            projection = tracker.finish()
                            final = monitor.finish(); monitor = None
                            actual, unknown = _actual(final)
                            diag_results = [x['result'] for x in diagnostic_phases.values()]
                            if any(not isinstance(x.get('resources'),dict) or x['resources'].get('cpu_seconds') is None for x in diag_results):
                                unknown.update({d:{'reason':'diagnostic resource measurement missing','upper_bound':None} for d in _DIMS})
                            else:
                                actual['amounts']['cpu_seconds'] = max(actual['amounts']['cpu_seconds'], sum(x['resources']['cpu_seconds'] for x in diag_results) + final['coordinator_cpu_seconds'])
                            settled = ledger.settle(stable_id('reservation',[run,episode,rid]), actual, unknown)
                            _event(store, 'wp06_keep_cost', episode, rid, {'actual':actual,'unknown':unknown,'tracking':projection})
                            if development:
                                da={'cpu_seconds':actual['amounts']['cpu_seconds'],'disk_bytes':actual['amounts']['disk_bytes'],'peak_memory_bytes':actual['amounts']['memory_bytes']}
                                if development.settle(development_id,da,unknown) != 'settled':raise ValueError('development keep cost unsettled')
                            if settled['status'] != 'settled' or projection['status'] != 'projected': raise ValueError('keep cost or tracking incomplete')
                            continue
                        prepared = prepare_round(plan, str(plan_path), plan_ref['sha256'], task, rid,
                            store.active_checkpoint(episode), _previous(store, episode, rid), wp06_action=proposal['action'])
                    try:
                        planned = reserve_and_plan(store, ledger, run, episode, prepared, phase_config,
                                                   root / 'rounds' / task / ('%02d' % rid), prebound=prebound)
                    except ValueError as exc:
                        existing = store.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?',
                                                            (episode, rid)).fetchone()
                        if existing and existing[0] == 'observed':
                            _admission_keep(store, episode, rid, str(exc))
                        raise ValueError('admission rejected; keep acknowledged, stop for accounting: ' + str(exc)) from exc
                    phases = invoke_round_phases(store, ledger, episode, planned)
                    evaluation = evaluate_round(planned, phases, config['gate_config'], True)
                    pre_sample = monitor.snapshot()
                    pre_actual, pre_unknown = _actual(pre_sample)
                    observed = [phase['result'] for phase in list(phases.values()) + list(diagnostic_phases.values()) if phase is not None]
                    missing = [r for r in observed if not isinstance(r.get('resources'), dict)
                               or any(r['resources'].get(d) is None for d in
                                      ('wall_seconds', 'cpu_seconds', 'peak_rss_bytes', 'disk_bytes'))]
                    if missing:
                        pre_unknown.update({d: {'reason': 'executor resource measurement missing', 'upper_bound': None}
                                            for d in _DIMS})
                    cpu_subprocess = sum(r['resources']['cpu_seconds'] for r in observed if r not in missing)
                    pre_actual['amounts']['cpu_seconds'] = max(pre_actual['amounts']['cpu_seconds'],
                                                              cpu_subprocess + pre_sample['coordinator_cpu_seconds'])
                    preliminary = ledger.prepare_settlement(planned['reservation_id'], pre_actual, pre_unknown)
                    tail = RoundMeasurement(root)
                    try:
                        outcome = decide_and_acknowledge(store, episode, planned, phases, evaluation,
                                                         root / 'published', preliminary=True, platform=platform)
                        if outcome.get('status') != 'active':
                            raise ValueError('local decision not acknowledged')
                        projection = tracker.finish()
                    finally:
                        tail_sample = tail.finish()
                    final = monitor.finish()
                    monitor = None
                    actual, unknown = _actual(final)
                    if missing:
                        unknown.update({d: {'reason': 'executor resource measurement missing', 'upper_bound': None}
                                        for d in _DIMS})
                    actual['amounts']['cpu_seconds'] = max(actual['amounts']['cpu_seconds'],
                                                          cpu_subprocess + final['coordinator_cpu_seconds'])
                    tail_amount = {d: tail_sample[d] for d in _DIMS}
                    tail_check = ledger.check_execution(planned['reservation_id'], tail_amount, 'reserve_finalize')
                    _event(store, 'replay_finalization_measurement', episode, rid,
                           {'tail': tail_sample, 'preliminary': preliminary,
                            'tracking': projection, 'accounting_cutoff': _COVERAGE})
                    settled = ledger.settle(planned['reservation_id'], actual, unknown)
                    if development:
                        da={'cpu_seconds':actual['amounts']['cpu_seconds'],'disk_bytes':actual['amounts']['disk_bytes'],'peak_memory_bytes':actual['amounts']['memory_bytes']}
                        if development.settle(development_id,da,unknown) != 'settled':raise ValueError('development industrial cost unsettled')
                    if tail_check['fuse'] or settled['status'] != 'settled' or projection['status'] != 'projected':
                        raise ValueError('finalization failed or exceeded budget; next release blocked')
                finally:
                    if monitor is not None:
                        monitor.finish()
        summary = {'schema_version': 1, 'status': 'completed', 'evidence_level': 'E',
                   'main_complete': tasks == ['A', 'B', 'C'] and count == 10,
                   'task_summaries': _summary(store, episodes, config.get('policy')),
                   'limits': 'Public development data; no V/generalization or official-score claim. '
                             'Toluene support is five; uncertainty remains.',
                   'accounting_cutoff': _COVERAGE}
        target = root / 'summary.json'
        target.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        store.export_events(str(root / 'events.jsonl'))
        return dict(summary, output_dir=str(root))
    finally:
        if setup_monitor is not None:
            setup_monitor.finish()
        if config.get('policy') in ('wp06-local27b-v1', 'wp06-cloud27b-v1', 'wp07-experiment-v1'):
            store.export_events(str(root / 'events-latest.jsonl'))
        store.close()
        if development is not None:
            development.close()
