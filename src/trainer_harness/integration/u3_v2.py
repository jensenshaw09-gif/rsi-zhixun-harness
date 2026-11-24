"""Trusted U3/U4 stage accounting; the RunStore remains the state authority."""
from dataclasses import dataclass
import json
from pathlib import Path
from trainer_harness.integration.u2_compare import training_attempts, CompareBudgetLedger
from trainer_harness.runtime._common import digest
from trainer_harness.runtime.budget import memory_accounting_mode

@dataclass(frozen=True)
class StagePolicy:
    rounds: int
    allocation: int

    def __post_init__(self):
        if type(self.rounds) is not int or not 1 <= self.rounds <= 10:
            raise ValueError('rounds must be in 1..10')
        if type(self.allocation) is not int or not self.rounds + 1 <= self.allocation <= self.rounds + 7:
            raise ValueError('allocation must cover baseline and at most six detail calls')

    def phase(self, *, round_id, round_attempts, episode_attempts):
        if any(type(v) is not int or v < 0 for v in (round_attempts, episode_attempts)):
            raise ValueError('invalid persisted attempt count')
        if type(round_id) is not int or not 1 <= round_id <= self.rounds:
            raise ValueError('round outside frozen stage')
        if round_attempts > episode_attempts:
            raise ValueError('inconsistent persisted counts')
        first = round_id == 1 and round_attempts == 0
        remaining = self.allocation - episode_attempts
        required = (2 if first else 1) + self.rounds - round_id
        if remaining < required:
            raise ValueError('remaining final calls are reserved')
        if first:
            return 'summary'
        return 'detail_or_final' if remaining > required else 'final'


# Same released-data projection as U2, generalized only for completed prior rounds.
from copy import deepcopy
from trainer_harness.evaluation.u2_views import (_digest, _sha, _read_manifest, _predictions, _metrics, _groups, _status, _safe, MIN_SUPPORT, VERSION)

def build_stage_views(task_id, summary, released_predictions, released_metadata, history, budget, identity):
    """Return overview and registry for the frozen U2 interface.

    released_metadata is the current manifest used by summarize; predictions is
    its completed prediction manifest or None. identity supplies round_id and
    parent_checkpoint_sha256. history is None in round one and the trusted
    completed_feedback object in round two. All are host-owned inputs.
    """
    if task_id not in ('A', 'B', 'C') or not isinstance(summary, dict) or not isinstance(identity, dict):
        raise ValueError('invalid task, summary or identity')
    rid = identity.get('round_id')
    if type(rid) is not int or not 1 <= rid <= 10:
        raise ValueError('only U2 rounds 1 and 2 are supported')
    if summary.get('task') != task_id or not _sha(summary.get('summary_sha256')) or _digest({k: v for k, v in summary.items() if k != 'summary_sha256'}) != summary['summary_sha256']:
        raise ValueError('summary identity or hash mismatch')
    manifest = released_metadata
    if (not isinstance(manifest, dict) or manifest != summary.get('current_manifest')
            or manifest.get('task_id') != task_id or manifest.get('allowed_final') is True
            or manifest.get('allowed_final_eval') is True
            or not (manifest.get('allowed_train') is True or manifest.get('allowed_selection') is True)
            or type(manifest.get('released_round')) is not int or not 0 <= manifest['released_round'] <= rid
            or manifest.get('label_status') not in ('available', 'unavailable')):
        raise ValueError('current manifest is not a legal released T/S input')
    parent = identity.get('parent_checkpoint_sha256')
    if not _sha(parent) or parent != summary.get('prediction_checkpoint_sha256'):
        raise ValueError('parent checkpoint mismatch')
    rows = _read_manifest(manifest, task_id)
    reference = summary.get('reference_manifest')
    if (not isinstance(reference, dict) or reference.get('task_id') != task_id
            or reference.get('allowed_final') is True or reference.get('allowed_final_eval') is True
            or not (reference.get('allowed_train') is True or reference.get('allowed_selection') is True)
            or type(reference.get('released_round')) is not int
            or not 0 <= reference['released_round'] <= rid):
        raise ValueError('reference manifest is not a legal released T/S input')
    _read_manifest(reference, task_id)
    pred = _predictions(released_predictions, manifest, rows, parent, task_id)
    if len(rows) != summary.get('sample_count'):
        raise ValueError('summary count mismatch')
    labels = manifest['label_status']
    metrics = _metrics(task_id, rows, pred, labels)
    if metrics != summary.get('supervised_metrics'):
        raise ValueError('summary and current prediction metrics mismatch')
    if rid == 1 and history not in (None, [], {}):
        raise ValueError('first round cannot contain prior feedback')
    if rid > 1:
        if not isinstance(history, dict) or not isinstance(history.get('previous_result'), dict):
            raise ValueError('second round requires trusted completed feedback')
        prior = history['previous_result']
        if (prior.get('round_id') != rid - 1 or not all(k in prior for k in
                ('operation_id', 'submission_id', 'evaluation', 'evaluation_sha256', 'decision', 'ack'))
                or not all(k in history for k in ('industrial_cost', 'model_attempts'))):
            raise ValueError('prior feedback identity incomplete')
    else:
        prior = None
    partition = 'S' if manifest.get('allowed_selection') is True else 'T'
    registry = {}

    def add(kind, values, source_identity, part=partition, round_id=rid):
        ref = 'u2e-' + _digest(source_identity)[:20]
        entry = {'partition': part, 'round_id': round_id, 'kind': kind, **deepcopy(values)}
        entry['content_sha256'] = _digest(entry)
        if ref in registry and registry[ref] != entry:
            raise ValueError('evidence identity collision')
        registry[ref] = entry
        return ref

    source = {'task_id': task_id, 'round_id': rid, 'data_sha256': manifest['sha256'],
              'prediction_sha256': released_predictions.get('sha256') if released_predictions else None,
              'parent_checkpoint_sha256': parent, 'summary_sha256': summary['summary_sha256']}
    current_ref = add('released_current', {'support': len(rows), 'status': _status(len(rows), metrics),
                         'values': {'metrics': metrics, 'label_status': labels},
                         'provenance': {'data_sha256': manifest['sha256'], 'summary_sha256': summary['summary_sha256'],
                                        'prediction_sha256': source['prediction_sha256']}}, dict(source, kind='released_current'))
    if task_id == 'A':
        class_status = None if metrics is None else [
            {'class': name, 'support': n, 'status': _status(n, f1)}
            for name, n, f1 in zip(metrics['classes'], metrics['support'], metrics['class_f1'])]
        diagnostics = {'classes': metrics, 'class_reliability': class_status,
                       'status': _status(len(rows), metrics)}
    else:
        fields = ('bearing', 'life_stage') if task_id == 'B' else ('operating_condition', 'condition')
        diagnostics = {field: _groups(task_id, rows, pred, labels, field,
                       enabled=field != 'life_stage' or manifest.get('life_stage_preregistered') is True)
                       for field in fields}
        if task_id == 'C':
            diagnostics['overestimate_tail'] = None if metrics is None else {
                'positive_error_rate': metrics['positive_error_rate'], 'positive_error_p95': metrics['positive_error_p95'], 'units': metrics['units']}
    diagnostic_ref = add('aggregate_diagnostics', {'support': len(rows), 'status': _status(len(rows), metrics), 'values': diagnostics,
                          'provenance': {'data_sha256': manifest['sha256'], 'prediction_sha256': source['prediction_sha256']}},
                         dict(source, kind='aggregate_diagnostics'))
    prior_ref = None
    if prior is not None:
        prior_ref = add('prior_feedback', dict(deepcopy(history), evaluation=deepcopy(prior['evaluation']),
                        decision=deepcopy(prior['decision'])), {'task_id': task_id, 'kind': 'prior_feedback',
                        'feedback_sha256': _digest(history)}, part='S', round_id=rid - 1)
    candidates = []
    if task_id != 'A':
        for field in fields:
            for group in diagnostics[field]['groups']:
                m = group['metrics']
                if group['status'] == 'supported' and m is not None and m['mae'] is not None:
                    candidates.append((m['mae'], field, group['value'], group['support']))
    elif metrics is not None:
        for name, count, f1 in zip(metrics['classes'], metrics['support'], metrics['class_f1']):
            if count >= MIN_SUPPORT and f1 is not None:
                candidates.append((1 - f1, 'class', name, count))
    worst = None
    if candidates:
        score, field, value, support = sorted(candidates, key=lambda x: (-x[0], x[1], x[2]))[0]
        worst = {'metadata_field': field, 'value': value,
                 'error': score, 'measure': 'one_minus_f1' if task_id == 'A' else 'mae',
                 'support': support, 'status': 'supported'}
    overview = {'task_id': task_id, 'round_id': rid, 'parent_checkpoint_sha256': parent,
                'data_sha256': manifest['sha256'], 'support': len(rows), 'label_status': labels,
                'reliability': _status(len(rows), metrics), 'current_metrics': metrics,
                'reference_metrics': summary.get('reference_supervised_metrics'),
                'previous_metrics': deepcopy(prior['evaluation']) if prior is not None else None,
                'worst_group': worst, 'budget': deepcopy(budget),
                'recent_feedback': deepcopy(history) if prior is not None else None,
                'recent_action': deepcopy(history.get('action')) if isinstance(history, dict) else None,
                'failure_state': deepcopy(history.get('failure_state')) if isinstance(history, dict) else None,
                'alerts': deepcopy(summary.get('alerts', [])), 'missing_evidence': deepcopy(summary.get('missing_evidence', [])),
                'composition': deepcopy(summary.get('strata', [])),
                'diagnostic_triggers': deepcopy(summary.get('diagnostic_triggers', {})),
                'source_refs': {'current': current_ref, 'diagnostics': diagnostic_ref, 'prior': prior_ref}}
    if (metrics is None or summary.get('reference_supervised_metrics') is None
            or len(rows) < MIN_SUPPORT or 'low_support' in overview['alerts']):
        overview['diagnostic_triggers']['labeled_error'] = None
    result = {'overview': overview, 'evidence_registry': registry, 'view_version': VERSION}
    _safe(result)
    result['payload_sha256'] = _digest(result)
    return result


def stage_context(store, run, episode, rid, prepared, config, plan, prediction, output_dir):
    from trainer_harness.integration.dsh_loop import completed_feedback
    from trainer_harness.evaluation.summary import summarize
    from trainer_harness.evaluation.verify import project_released_manifest
    from trainer_harness.runtime._common import stable_id
    task = config['tasks'][0]
    counts = training_attempts(store, package_run_ids=config['package_run_ids'], episode_id=episode, round_id=rid)
    row = store.connection.execute('SELECT reservation_id,estimate_json,status FROM reservations WHERE episode_id=? AND round_id=?', (episode,rid)).fetchall()
    if len(row) != 1 or row[0]['status'] != 'reserved':
        raise ValueError('active original industrial reservation required')
    estimate = json.loads(row[0]['estimate_json'])
    budget = {'current_reservation': {'reservation_id':row[0]['reservation_id'], 'status':row[0]['status'],
              'amounts':estimate['amounts'], 'phase_bounds':{k:estimate[k] for k in ('train_upper','evaluation_upper','reserve_finalize')}}, 'training_attempts': {k:v for k,v in counts.items() if k!='attempts'},
              'training_limits': config['training_limits'],
              'remaining_after_reservations': CompareBudgetLedger(store, config).remaining(run,episode,rid),
              'model_limits': config['model_limits'], 'unknown_model_device_cost': True}
    from trainer_harness.runtime.dsh_budget import AttemptBudget
    budget['model_accounting'] = {k: config[k] for k in ('project_id', 'package_id')}
    budget['model_remaining'] = AttemptBudget(store, config['project_id'], config['package_id'], config['model_limits'])._remaining(episode, rid)
    allocation = config.get('model_episode_allocations')
    if config.get('stage_version') == 'u3-v2':
        used = store.connection.execute('SELECT count(*) FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
            (config['project_id'], config['package_id'], run, episode)).fetchone()[0]
        from trainer_harness.integration.u2_compare import _read_ref
        matrix = _read_ref(config['matrix_ref'])
        future = []
        for entry in matrix['episodes']:
            if entry['run_id'] == run:
                continue
            other_ep = stable_id('episode', [entry['run_id'], entry['tasks'][0]])
            completed = store.connection.execute("SELECT count(*) FROM rounds WHERE episode_id=? AND state='submitted'", (other_ep,)).fetchone()[0]
            attempts = store.connection.execute('SELECT count(*) FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
                (config['project_id'], config['package_id'], entry['run_id'], other_ep)).fetchone()[0]
            remaining = max(0, entry['rounds'] - completed) + (1 if attempts == 0 else 0)
            if remaining:
                future.append({'run_id':entry['run_id'], 'baseline_calls':remaining})
        future_baseline = sum(entry['baseline_calls'] for entry in future)
        own_final_calls = 1 + config['rounds'] - rid
        if budget['model_remaining']['package']['attempts'] < (2 if rid == 1 else 1) + config['rounds'] - rid + future_baseline:
            raise ValueError('future episode baseline calls are not available')
        budget['effective_model_allocation'] = {'episode_attempts': config['episode_allocation'],
            'used_attempts': used, 'remaining_attempts': max(0, config['episode_allocation'] - used),
            'own_remaining_final_calls': own_final_calls, 'future_episode_baseline_calls': future_baseline,
            'future_episode_count': len(future),
            'authority': 'frozen stage allocation; package-bound hard caps unchanged'}
    elif allocation is not None:
        used = store.connection.execute('SELECT count(*) FROM dsh_model_attempts WHERE project_id=? AND package_id=? AND run_id=? AND episode_id=?',
            (config['project_id'], config['package_id'], run, episode)).fetchone()[0]
        budget['effective_model_allocation'] = {'episode_attempts': allocation[task],
            'used_attempts': used, 'remaining_attempts': max(0, allocation[task] - used),
            'authority': 'Root frozen scheduling allocation; original ledger caps and remaining unchanged'}
    # Only released current and reference data enter the accepted summary API.
    ref, _ = project_released_manifest(config['replay_plan']['path'], config['replay_plan']['sha256'], task, rid, 'reference_manifest')
    initial = plan['tasks'][task]
    summary = summarize(task, ref, prepared['selection_manifest'],
        {'initial_checkpoint': initial['initial_checkpoint'],
         'initial_checkpoint_sha256': initial['initial_checkpoint_sha256'],
         'parent_checkpoint_sha256': prepared['parent']['sha256'], 'prediction_phase':'pre_training'},
        {'reference': None, 'current': prediction}, {'output_dir': str(Path(output_dir) / 'views' / str(rid))})
    feedback = completed_feedback(store,episode,rid,rid-1,stable_id('operation',[run,rid-1])) if rid > 1 else None
    if feedback is not None:
        proposal = store.connection.execute('SELECT event_json FROM events WHERE event_id=?',
            (stable_id('dsh-session-result',[episode,rid-1]),)).fetchone()
        if proposal:
            feedback['action'] = json.loads(proposal[0])['result'].get('final_json',{}).get('action')
    views = build_stage_views(task, summary, prediction, prepared['selection_manifest'], feedback, budget,
        {'round_id':rid,'parent_checkpoint_sha256':prepared['parent']['sha256']})
    payload = {'task_id':task,'stage_protocol':'u3-v2','released_summary':views['overview'],
               'evidence_registry':views['evidence_registry'],'view_version':views['view_version'],
               'views_payload_sha256':views['payload_sha256']}
    # Accepted VIEWS and original host fields remain intact. These facts come
    # from the actual public summary, with no model-visible file locations.
    payload['released_summary']['data_identity'] = {
        'reference_sha256': ref['sha256'], 'current_sha256': prepared['selection_manifest']['sha256'],
        'prediction_sha256': prediction['sha256'], 'summary_sha256': summary['summary_sha256'],
        'reference_released_round': ref['released_round'],
        'current_released_round': prepared['selection_manifest']['released_round']}
    payload['released_summary']['drift_basis'] = {
        'feature_count': summary['feature_stats']['count'],
        'feature_stats_sha256': summary['feature_stats']['sha256'],
        'normalization_checkpoint_sha256': summary['feature_stats']['normalization_checkpoint_sha256'],
        'top_changes': [{'feature': x['path'], 'delta_z': x['delta_z'],
            'reference_finite_count': x['reference']['finite_count'], 'current_finite_count': x['current']['finite_count'],
            'constant_reference': x['constant_reference']} for x in summary['feature_stats']['top_changes']],
        'interpretation': 'raw normalization change; support and composition confounding remain explicit'}
    if feedback is not None: payload['previous_result'] = feedback['previous_result']
    context = {'contract_version':'dsh-control-v1','run_id':run,'episode_id':episode,'round_id':rid,
        'request_id':stable_id('request',[run,rid]),'operation_id':stable_id('operation',[run,rid]),
        'payload':payload,'payload_sha256':digest(payload)}
    from trainer_harness.memory.u3_history import apply_history
    current = {'task_id': task, 'schema': config['history_schema'], 'protocol': 'L',
               'stage': 'first-round' if rid == 1 else 'later-round', 'train_sha256': prepared['train_manifest']['sha256'],
               'selection_sha256': prepared['selection_manifest']['sha256'],
               'gate_sha256': config['gate_ref']['sha256'], 'parent_sha256': prepared['parent']['sha256']}
    context = apply_history(context, config['history_arm'], config.get('history_manifest'),
                            config.get('history_manifest_sha256'), current)
    context['payload_sha256'] = digest(context['payload'])
    return context




def make_u3_matrix(episode_specs, *, with_history=True):
    """Freeze six independent pair identities and same-run H0 continuation."""
    import copy
    entries = copy.deepcopy(episode_specs)
    expected = [(task, arm) for task in 'ABC' for arm in (('H0','H1') if with_history else ('H0',))]
    if not isinstance(entries, list) or len(entries) != len(expected):
        raise ValueError('exactly one supplied episode per task and arm required')
    index = {}
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get('tasks'), list) or len(e['tasks']) != 1:
            raise ValueError('episode task identity required')
        key=(e['tasks'][0],e.get('history_arm'))
        if key in index or key not in expected:
            raise ValueError('duplicate or unexpected episode')
        if e.get('rounds') != (2 if key[1]=='H0' else 1) or e.get('method_id') != 'D':
            raise ValueError('invalid episode protocol')
        StagePolicy(e['rounds'],e.get('episode_allocation'))
        if e['episode_allocation'] != e['rounds'] + 1:
            raise ValueError('U3 probes reserve baseline calls; extra capacity is repair only')
        for field in ('run_id','output_dir','initial_parent_sha256','first_train_sha256','first_selection_sha256','gate_sha256'):
            if not isinstance(e.get(field),str) or not e[field]: raise ValueError('missing episode identity: '+field)
        index[key]=e
    ordered = [index[key] for key in expected]
    if len({e['run_id'] for e in ordered}) != len(ordered) or len({e['output_dir'] for e in ordered}) != len(ordered):
        raise ValueError('run identities and outputs must be unique')
    if sum(e['episode_allocation'] for e in ordered) > 18:
        raise ValueError('U3 episode allocations exceed package')
    if with_history:
        for task in 'ABC':
            a,b=index[(task,'H0')],index[(task,'H1')]
            if any(a[k]!=b[k] for k in ('initial_parent_sha256','first_train_sha256','first_selection_sha256','gate_sha256')):
                raise ValueError('paired first-round inputs differ')
    operations=[{'run_id':e['run_id'],'round_id':1} for e in ordered]
    operations += [{'run_id':index[(task,'H0')]['run_id'],'round_id':2} for task in 'ABC']
    return {'stage':'U3','episodes':ordered,'operations':operations}


def make_u4_matrix(episode_specs, rule_runs, *, h0_sha256, f_sha256):
    """Freeze ten-round U4 model arms; deduplicate F when its bytes equal H0."""
    import copy, re
    if any(not isinstance(x,str) or not re.fullmatch('[0-9a-f]{64}',x) for x in (h0_sha256,f_sha256)):
        raise ValueError('frozen H0/F hashes required')
    deduplicated = h0_sha256 == f_sha256
    arms = ('H0',) if deduplicated else ('H0','F')
    expected = [(task,arm) for arm in arms for task in 'ABC']
    entries=copy.deepcopy(episode_specs)
    if not isinstance(entries,list) or len(entries)!=len(expected):
        raise ValueError('U4 episode count differs from deduplicated matrix')
    index={}
    for e in entries:
        if not isinstance(e,dict) or not isinstance(e.get('tasks'),list) or len(e['tasks'])!=1:
            raise ValueError('U4 task identity required')
        key=(e['tasks'][0],e.get('method_label'))
        if (key not in expected or key in index or e.get('rounds')!=10 or e.get('method_id')!='D'
                or e.get('history_arm') != ('H0' if key[1]=='H0' else 'H1')):
            raise ValueError('invalid U4 episode')
        memory_accounting_mode(e)
        StagePolicy(10,e.get('episode_allocation'))
        if not e.get('run_id') or not e.get('output_dir'):
            raise ValueError('fresh U4 run and output required')
        index[key]=e
    ordered=[index[key] for key in expected]
    if len({e['run_id'] for e in ordered})!=len(ordered) or len({e['output_dir'] for e in ordered})!=len(ordered):
        raise ValueError('duplicate U4 run or output')
    if sum(e['episode_allocation'] for e in ordered)>72:
        raise ValueError('U4 model allocation exceeded')
    if not deduplicated:
        for task in 'ABC':
            left,right=index[(task,'H0')],index[(task,'F')]
            if memory_accounting_mode(left) != memory_accounting_mode(right):
                raise ValueError('paired U4 memory accounting differs')
            if left['episode_allocation'] != right['episode_allocation']:
                raise ValueError('paired U4 allocations must match')
            if any(not left.get(k) or left.get(k) != right.get(k) for k in
                   ('initial_parent_sha256','first_train_sha256','first_selection_sha256','gate_sha256','releases_sha256')):
                raise ValueError('paired U4 initial conditions differ')
    if (not isinstance(rule_runs,list) or len(rule_runs)!=3 or {r.get('task') for r in rule_runs}!={'A','B','C'}
            or any(not isinstance(r.get('run_id'),str) or not r['run_id'] or not isinstance(r.get('rule_contract_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',r['rule_contract_sha256']) for r in rule_runs)
            or len({r['run_id'] for r in rule_runs}) != 3):
        raise ValueError('three distinct R rule tracks required')
    for rule in rule_runs:
        memory_accounting_mode(rule)
        model=index[(rule['task'],'H0')]
        if memory_accounting_mode(rule) != memory_accounting_mode(model):
            raise ValueError('U4 R and H0 memory accounting differs')
        if any(not rule.get(k) or rule.get(k)!=model.get(k) for k in
               ('initial_parent_sha256','releases_sha256','gate_sha256')):
            raise ValueError('U4 R and H0 initial conditions differ')
    return {'stage':'U4','episodes':ordered,'operations':[{'run_id':e['run_id'],'round_id':1} for e in ordered],
            'rule_runs':copy.deepcopy(rule_runs),'h0_sha256':h0_sha256,'f_sha256':f_sha256,
            'deduplicated':deduplicated}


def verify_history_sources(manifest, documents):
    """Verify packaged earlier E exports against each frozen case's source."""
    import json
    from trainer_harness.dataflow.api import digest as file_digest
    if not isinstance(documents, dict): raise ValueError('source document mapping required')
    for case in manifest['cases']:
        source = case['source']
        ref = documents.get(source['content_sha256'])
        if not isinstance(ref, str) or file_digest(ref) != source['content_sha256']:
            raise ValueError('historical source file hash mismatch')
        document = json.loads(Path(ref).read_text(encoding='utf-8-sig'))
        if document.get('run_id') != source['run_id']:
            raise ValueError('historical source run differs')
        rounds = document.get('rounds', [])
        outbox = document.get('outbox', [])
        if len(rounds) < 2 or any(x.get('state') != 'submitted' for x in rounds) or len(outbox) < 2 or any(x.get('status') != 'active' for x in outbox):
            raise ValueError('historical run is incomplete')
        matches = [e for e in document.get('events', []) if e.get('event_id') == source['event_id']]
        if len(matches) != 1 or matches[0].get('event_sha256') != source['event_sha256']:
            raise ValueError('historical event identity mismatch')
        for event in document.get('events', []):
            body = json.loads(event['event_json'])
            if body.get('event_id') != event['event_id'] or digest(body) != event['event_sha256']:
                raise ValueError('historical event hash mismatch')
    return True


def validate_stage_config(config, *, continuation=False, preparation=False):
    """Fail closed until all frozen inputs and ledger identities are verified."""
    memory_accounting_mode(config['limits'])
    import json, re, sqlite3
    from trainer_harness.dataflow.api import digest as file_digest, visible_round
    from trainer_harness.executor.checkpoint import BASELINES
    from trainer_harness.evaluation.api import _POLICY_JSON
    from trainer_harness.integration.u2_compare import _read_ref, PROFILES
    from trainer_harness.integration.budget_binding import bind_budget
    from trainer_harness.dsh.backend import _provider_patch
    if config.get('stage_version') != 'u3-v2' or config.get('comparison_version') is not None:
        raise ValueError('new stage identity required')
    if config.get('package_stage') not in ('U3', 'U4') or config.get('method_id') != 'D':
        raise ValueError('unknown stage or model method')
    tasks = config.get('tasks')
    if not isinstance(tasks, list) or len(tasks) != 1 or tasks[0] not in ('A', 'B', 'C'):
        raise ValueError('one ABC task required')
    task = tasks[0]
    policy = StagePolicy(config.get('rounds'), config.get('episode_allocation'))
    if config.get('package_stage') == 'U3' and policy.allocation != policy.rounds + 1:
        raise ValueError('U3 extra calls are reserved for necessary repair')
    if (config.get('schema_version') != 1 or config.get('protocol') != 'L' or config.get('seed') != 42
            or config.get('optimizer') != 'Adam' or config.get('request_cap') != 9600
            or config.get('metadata_limit') != 1000 or config.get('limits', {}).get('deadline_utc', 'missing') is not None):
        raise ValueError('frozen industrial or request policy changed')
    for key in ('run_id', 'project_id', 'package_id'):
        if not isinstance(config.get(key), str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', config[key]):
            raise ValueError('invalid identity: ' + key)
    stage = config['package_stage']
    calls, tokens, trains = (18, 172800, 11) if stage == 'U3' else (72, 691200, 90)
    limits = config['model_limits']
    if set(limits) != {'project','package','episode','round'} or any(
            set(v) != {'attempts','tokens'} or any(type(n) is not int or n <= 0 for n in v.values())
            for v in limits.values()):
        raise ValueError('positive integer model caps required')
    if (limits['project'] != {'attempts': 300, 'tokens': 2000000}
            or limits['package'] != {'attempts': calls, 'tokens': tokens}
            or limits['episode']['attempts'] != (6 if stage == 'U3' else 17)
            or limits['episode']['tokens'] != (57600 if stage == 'U3' else 163200)
            or limits['round']['attempts'] != 3 or limits['round']['tokens'] != 28800):
        raise ValueError('model budget differs from authorized stage')
    if (config['training_limits'] != {'global': 220, 'package': trains, 'episode': policy.rounds, 'round': 1}
            or config.get('max_trains') != policy.rounds):
        raise ValueError('training budget differs from stage')
    if (set(config['resource_limits']) != {'global', 'package'} or any(
            set(v) != {'cpu_seconds', 'disk_bytes'} or any(type(n) is not int or n <= 0 for n in v.values())
            for v in config['resource_limits'].values())):
        raise ValueError('positive integer resource caps required')
    if config['resource_limits']['global'] != {'cpu_seconds':18000, 'disk_bytes':10000000000}:
        raise ValueError('global resource budget changed')
    if config['resource_limits']['package']['cpu_seconds'] > (1500 if stage == 'U3' else 12000):
        raise ValueError('stage CPU cap exceeded')
    if config['resource_limits']['package']['disk_bytes'] > (1000000000 if stage == 'U3' else 5000000000):
        raise ValueError('stage disk cap exceeded')
    if config['limits']['run']['memory_bytes'] != 8000000000:
        raise ValueError('memory cap changed')
    if config.get('history_arm') not in ('H0', 'H1') or config.get('history_schema') != 'released-summary-v1':
        raise ValueError('invalid history arm or released schema')
    if config['history_arm'] == 'H1':
        from trainer_harness.memory.u3_history import validate_manifest
        validate_manifest(config['history_manifest'], config['history_manifest_sha256'])
        verify_history_sources(config['history_manifest'], config['history_source_documents'])
    profile = config['provider_profile']
    if profile not in PROFILES:
        raise ValueError('unknown provider')
    port, window = PROFILES[profile]
    provider = config['provider']
    if (provider['endpoint'] != 'http://127.0.0.1:' + str(port) + '/v1'
            or provider['model'] != 'bonsai2-heretic-27b' or provider['context_size'] != window
            or config['upstream'] != provider['endpoint'] or config['model'] != provider['model']
            or config['provider_patch_sha256'] != file_digest(_provider_patch({'provider_profile':profile}))):
        raise ValueError('provider contract changed')
    for key in ('python_executable', 'sdk_python', 'database'):
        if not Path(config[key]).is_file(): raise ValueError('missing ' + key)
    if Path(config['python_executable']).resolve() == Path(config['sdk_python']).resolve():
        raise ValueError('distinct actual interpreters required')
    if not Path(config['source_root']).is_dir() or Path(config['output_dir']).exists() != continuation:
        raise ValueError('missing legal source or invalid output state')
    plan = _read_ref(config['replay_plan'])
    initial = plan['tasks'][task]
    if initial['initial_checkpoint_sha256'] != BASELINES[task] or file_digest(initial['initial_checkpoint']) != BASELINES[task]:
        raise ValueError('official parent checkpoint changed')
    releases = [visible_round(plan, task, rid) for rid in range(1, policy.rounds + 1)]
    if digest(releases) != config['releases_sha256']:
        raise ValueError('released sequence changed')
    if any(r.get('protocol') != 'L' or r['train_manifest']['rows'] < 1 or r['selection_manifest']['rows'] < 1 for r in releases):
        raise ValueError('unreleased or empty data')
    if config['gate_config'] != json.loads(_POLICY_JSON) or _read_ref(config['gate_ref']) != config['gate_config']:
        raise ValueError('original adoption gate changed')
    measurement = _read_ref(config['measurement_source_ref'])
    if config['task_budgets'] != {task: measurement['task_budgets'][task]}:
        raise ValueError('industrial measurements changed')
    budget = config['task_budgets'][task]
    from trainer_harness.integration.budget_binding import bind_u3_budget
    bind_u3_budget(config, config['limits']['run'])
    if config.get('sdk_cache') and config.get('package_stage') not in ('U3', 'U4'):
        raise ValueError('shared SDK cache restricted to U3/U4 D')
    if config.get('runtime_envelope_ref') or config.get('sdk_cache'):
        extra = {'src/trainer_harness/executor/resources.py',
                 'src/trainer_harness/integration/measurement.py',
                 'src/trainer_harness/integration/budget_binding.py'}
        if not extra.issubset(config['source_hashes']):
            raise ValueError('runtime repair source hashes missing')
        if config['run_manifest_template']['runtime'].get('runtime_envelope_ref') != config.get('runtime_envelope_ref'):
            raise ValueError('runtime plan manifest binding mismatch')
        if config['run_manifest_template']['runtime'].get('sdk_cache') != config.get('sdk_cache'):
            raise ValueError('SDK cache manifest binding mismatch')
    root = Path(__file__).resolve().parents[3]
    required = {'src/trainer_harness/integration/u3_v2.py', 'src/trainer_harness/integration/dsh_loop.py',
                'src/trainer_harness/integration/dsh_platform.py', 'src/trainer_harness/dsh/backend.py',
                'src/trainer_harness/dsh_tools/service.py', 'src/trainer_harness/memory/u3_history.py',
                'src/trainer_harness/runtime/dsh_gateway.py', 'src/trainer_harness/runtime/dsh_metering.py',
                'src/trainer_harness/integration/u2_compare.py', 'src/trainer_harness/evaluation/u2_views.py',
                'src/trainer_harness/evaluation/summary.py', 'src/trainer_harness/runtime/dsh_budget.py',
                'src/trainer_harness/runtime/budget.py', 'src/trainer_harness/runtime/store.py',
                'src/trainer_harness/tracking/offline.py', 'src/trainer_harness/integration/attempts.py',
                'src/trainer_harness/integration/rounds.py', 'src/trainer_harness/integration/u3_container.py'}
    if not required.issubset(config['source_hashes']):
        raise ValueError('required source hashes missing')
    for path, sha in config['source_hashes'].items():
        candidate = (root / path).resolve(strict=True)
        if not candidate.is_relative_to(root) or not candidate.is_file() or file_digest(candidate) != sha:
            raise ValueError('stage source bytes changed or outside source root')
    plugin = config['native_plugin']
    if (plugin.get('version') != 'u3-native-v1'
            or plugin.get('bundle_sha256') != file_digest(root/'plugins/industrial-harness/cordis.patch.yml')
            or plugin.get('plugin_sha256') != file_digest(root/'plugins/industrial-harness/index.mjs')):
        raise ValueError('native bundle bytes changed')
    matrix = _read_ref(config['matrix_ref'])
    episodes = matrix['episodes']
    if matrix.get('stage') != stage or not isinstance(episodes, list) or not episodes:
        raise ValueError('frozen stage matrix required')
    if any(e.get('method_id') != 'D' or e.get('history_arm') not in ('H0', 'H1') for e in episodes):
        raise ValueError('invalid model stage matrix arm')
    if any(type(e.get('rounds')) is not int or type(e.get('episode_allocation')) is not int for e in episodes):
        raise ValueError('invalid episode allowances')
    for item in episodes:
        StagePolicy(item['rounds'], item['episode_allocation'])
    if sum(e['episode_allocation'] for e in episodes) > calls:
        raise ValueError('matrix allocations exceed stage budget')
    if stage == 'U3':
        if any(e['episode_allocation'] != e['rounds'] + 1 for e in episodes):
            raise ValueError('U3 extra calls are reserved for necessary repair')
        arms = [(e.get('history_arm'), tuple(e.get('tasks', [])), e.get('rounds')) for e in episodes]
        full = [(arm, (task,), rounds) for task in 'ABC' for arm, rounds in (('H0',2), ('H1',1))]
        fallback = [('H0', (task,), 2) for task in 'ABC']
        if sorted(arms) not in (sorted(full), sorted(fallback)):
            raise ValueError('invalid U3 paired and continuation matrix')
        for task_name in 'ABC':
            pair = [e for e in episodes if e['tasks'] == [task_name]]
            if len(pair) == 2 and any(pair[0].get(k) != pair[1].get(k) or not pair[0].get(k)
                                      for k in ('initial_parent_sha256','first_train_sha256','first_selection_sha256','gate_sha256')):
                raise ValueError('paired arms differ in initial parent, released data or gate')
    else:
        expected_u4 = make_u4_matrix(episodes, matrix.get('rule_runs'), h0_sha256=matrix.get('h0_sha256'), f_sha256=matrix.get('f_sha256'))
        if any(matrix.get(k) != v for k,v in expected_u4.items()):
            raise ValueError('U4 matrix or F deduplication changed')
    entries = [x for x in episodes if x.get('run_id') == config['run_id']]
    if len(entries) != 1 or any(entries[0].get(k) != config.get(k) for k in ('run_id','tasks','rounds','episode_allocation','history_arm','output_dir','method_id')):
        raise ValueError('frozen matrix identity mismatch')
    first = releases[0]
    if stage == 'U4' and memory_accounting_mode(entries[0]) != memory_accounting_mode(config['limits']):
        raise ValueError('matrix memory accounting mismatch')
    if (stage == 'U4' and entries[0].get('releases_sha256') != config['releases_sha256']):
        raise ValueError('U4 release sequence differs from matrix')
    if (entries[0].get('initial_parent_sha256') != initial['initial_checkpoint_sha256']
            or entries[0].get('first_train_sha256') != first['train_manifest']['sha256']
            or entries[0].get('first_selection_sha256') != first['selection_manifest']['sha256']
            or entries[0].get('gate_sha256') != config['gate_ref']['sha256']):
        raise ValueError('matrix parent, initial inputs or gate changed')
    expected_scope = ([r['run_id'] for r in matrix['rule_runs']] if stage == 'U4' else []) + [e['run_id'] for e in matrix['episodes']]
    if config['package_run_ids'] != expected_scope or len(set(config['package_run_ids'])) != len(config['package_run_ids']):
        raise ValueError('package scope differs from frozen matrix')
    if config['history_arm'] == 'H1' and any(c['source']['run_id'] in config['package_run_ids'] for c in config['history_manifest']['cases']):
        raise ValueError('current matrix run cannot be a historical source')
    ops = matrix.get('operations')
    if stage == 'U3':
        expected_ops = []
        for task_name in 'ABC':
            for arm in ('H0','H1'):
                found = [e for e in episodes if e['tasks'] == [task_name] and e['history_arm'] == arm]
                if found: expected_ops.append({'run_id': found[0]['run_id'], 'round_id': 1})
        for task_name in 'ABC':
            item = next(e for e in episodes if e['tasks'] == [task_name] and e['history_arm'] == 'H0')
            expected_ops.append({'run_id': item['run_id'], 'round_id': 2})
        if ops != expected_ops:
            raise ValueError('U3 predeclared operation order changed')
    elif not isinstance(ops, list) or not ops:
        raise ValueError('frozen U4 operation order required')
    current_round = 2 if continuation else 1
    current_op = {'run_id':config['run_id'], 'round_id':current_round}
    if current_op not in ops:
        raise ValueError('run phase not present in frozen operation order')
    con = sqlite3.connect(Path(config['database']).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        row = con.execute('SELECT caps_json,metadata_limit FROM dsh_project_budget WHERE project_id=?', (config['project_id'],)).fetchone()
        if not row or json.loads(row[0]) != limits['project'] or row[1] != 1000:
            raise ValueError('original project budget identity mismatch')
        if not con.execute('SELECT 1 FROM dsh_import_reconciliations WHERE project_id=?', (config['project_id'],)).fetchone():
            raise ValueError('Root accounting reconciliation required')
        exists = bool(con.execute('SELECT 1 FROM runs WHERE run_id=?', (config['run_id'],)).fetchone())
        if exists != continuation:
            raise ValueError('run identity inconsistent with continuation')
        from trainer_harness.runtime._common import stable_id
        if stage == 'U4' and not preparation:
            for rule in matrix['rule_runs']:
                recorded = con.execute('SELECT manifest_json,manifest_sha256 FROM runs WHERE run_id=?', (rule['run_id'],)).fetchone()
                if (not recorded or digest(json.loads(recorded[0])) != recorded[1]
                        or json.loads(recorded[0]).get('runtime', {}).get('rule_contract_sha256') != rule['rule_contract_sha256']):
                    raise ValueError('U4 rule prepared identity mismatch')
                ep = stable_id('episode', [rule['run_id'], rule['task']])
                rows = con.execute('SELECT round_id,state FROM rounds WHERE episode_id=? ORDER BY round_id', (ep,)).fetchall()
                if len(rows) != 10 or any(r[0] != i or r[1] != 'submitted' for i,r in enumerate(rows,1)):
                    raise ValueError('U4 rule track is not complete')
                for rid in range(1,11):
                    out=con.execute('SELECT status FROM outbox WHERE episode_id=? AND round_id=?',(ep,rid)).fetchone()
                    res=con.execute('SELECT status,unknown_json FROM reservations WHERE episode_id=? AND round_id=?',(ep,rid)).fetchone()
                    if not out or out[0]!='active' or not res or res[0]!='settled' or res[1] is None or json.loads(res[1])!={}: 
                        raise ValueError('U4 rule track is not acknowledged and settled')
        # Admission sees only settlement/ACK states, never another arm's result.
        stop = ops.index(current_op)
        for index, op in enumerate([] if preparation else ops):
            item = next(e for e in episodes if e['run_id'] == op['run_id'])
            ep = stable_id('episode', [op['run_id'], item['tasks'][0]])
            rnd = con.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (ep, op['round_id'])).fetchone()
            if index >= stop:
                if rnd: raise ValueError('current or future operation already exists; reconcile')
                continue
            out = con.execute('SELECT status FROM outbox WHERE episode_id=? AND round_id=?', (ep, op['round_id'])).fetchone()
            res = con.execute('SELECT status,unknown_json FROM reservations WHERE episode_id=? AND round_id=?', (ep, op['round_id'])).fetchone()
            if not rnd or rnd[0] != 'submitted' or not out or out[0] != 'active' or not res or res[0] != 'settled' or res[1] is None or json.loads(res[1]) != {}:
                raise ValueError('prior frozen operation not acknowledged and settled')
    finally:
        con.close()
    from trainer_harness.integration.dsh_loop import build_execution_manifest, request_policy
    if config.get("request_policy") != request_policy(layered=True, stage=True):
        raise ValueError("frozen stage policy differs from execution")
    launch = build_execution_manifest(config)
    if (launch['run_id'] != config['run_id'] or launch['runtime']['task_ids'] != tasks
            or launch['runtime']['quotas'] != {'industrial': config['limits'], 'model': limits}
            or launch['trainer']['model_id'] != provider['model']
            or launch['trainer']['endpoint'] != provider['endpoint']
            or launch['trainer']['provider'] != profile
            or launch['trainer']['context_window'] != window
            or launch['trainer']['max_tokens'] != 1024
            or launch['trainer']['thinking'] is not False
            or launch['industrial']['tasks'][task]['initial_checkpoint_sha256'] != BASELINES[task]
            or launch['policy']['gate_config']['sha256'] != config['gate_ref']['sha256']):
        raise ValueError('run manifest does not match actual stage settings')
    return plan

def map_replay_plan(original, content_map, *, input_root):
    """Create a new portable manifest by immutable content, preserving original.

    Paths are accepted only under the mounted input root and only when their
    bytes match the pre-existing content hash; no input bytes are copied here.
    """
    import copy, hashlib
    root = Path(input_root).resolve(strict=True)
    if not root.is_dir() or not isinstance(content_map, dict):
        raise ValueError('mounted input root and content map required')
    mapped = copy.deepcopy(original)
    def file_for(sha):
        if not isinstance(sha, str) or len(sha) != 64 or sha not in content_map:
            raise ValueError('content identity missing from mapping')
        path = Path(content_map[sha])
        if path.is_symlink(): raise ValueError('symlink input rejected')
        resolved = path.resolve(strict=True)
        if not resolved.is_file() or not resolved.is_relative_to(root):
            raise ValueError('mapped content is outside input root')
        hasher = hashlib.sha256()
        with resolved.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        if hasher.hexdigest() != sha:
            raise ValueError('mapped content hash mismatch')
        return str(resolved)
    def visit(node):
        if isinstance(node, dict):
            if 'path' in node and 'sha256' in node:
                node['path'] = file_for(node['sha256'])
            if 'initial_checkpoint' in node and 'initial_checkpoint_sha256' in node:
                node['initial_checkpoint'] = file_for(node['initial_checkpoint_sha256'])
            for value in node.values(): visit(value)
        elif isinstance(node, list):
            for value in node: visit(value)
    visit(mapped)
    return mapped


_RULE_CONTRACT_FIELDS = ('run_id','tasks','replay_plan','releases_sha256','gate_ref','training_limits',
    'resource_limits','limits','source_hashes','project_id','package_id','output_dir','package_run_ids',
    'measurement_source_ref','python_executable','source_root')


def rule_contract_digest(config):
    return digest({key:config[key] for key in _RULE_CONTRACT_FIELDS})


def prepare_rule_spec(spec):
    """Compute immutable input and source identities for a Root supplied R spec."""
    import copy, hashlib
    from trainer_harness.dataflow.api import visible_round
    from trainer_harness.integration.u2_compare import _read_ref
    c=copy.deepcopy(spec); root=Path(__file__).resolve().parents[3]
    files=('integration/planner.py','integration/rounds.py','integration/u3_v2.py','integration/dsh_loop.py',
           'integration/dsh_platform.py','runtime/store.py','runtime/budget.py','integration/u2_compare.py',
           'integration/attempts.py','tracking/offline.py','evaluation/api.py')
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    c['source_hashes']={'src/trainer_harness/'+name:sha(root/'src/trainer_harness'/name) for name in files}
    plan=_read_ref(c['replay_plan']); task=c['tasks'][0]
    c['releases_sha256']=digest([visible_round(plan,task,r) for r in range(1,11)])
    return c


def validate_rule_config(config, *, preparation=False):
    """Check a predeclared U4 R run against the shared industrial contract."""
    if config.get('runtime_envelope_ref') is not None or config.get('sdk_cache') is not None:
        raise ValueError('U4 R has no model planner envelope or SDK cache')
    memory_accounting_mode(config['limits'])
    import json, re, sqlite3
    from trainer_harness.dataflow.api import digest as file_digest, visible_round
    from trainer_harness.executor.checkpoint import BASELINES
    from trainer_harness.evaluation.api import _POLICY_JSON
    from trainer_harness.integration.u2_compare import _read_ref
    from trainer_harness.integration.budget_binding import bind_budget
    if (config.get('stage_version')!='u3-v2' or config.get('package_stage')!='U4'
            or config.get('method_id')!='R' or config.get('rounds')!=10
            or config.get('protocol')!='L' or config.get('seed')!=42 or config.get('optimizer')!='Adam'):
        raise ValueError('U4 fixed rule contract required')
    tasks=config.get('tasks')
    if not isinstance(tasks,list) or len(tasks)!=1 or tasks[0] not in ('A','B','C'):
        raise ValueError('one U4 R task required')
    task=tasks[0]
    for key in ('run_id','project_id','package_id'):
        if not isinstance(config.get(key),str) or not re.fullmatch('[A-Za-z0-9_.-]{1,120}',config[key]):
            raise ValueError('invalid rule identity')
    if (config['training_limits'] != {'global':220,'package':90,'episode':10,'round':1}
            or config['resource_limits']['global'] != {'cpu_seconds':18000,'disk_bytes':10000000000}
            or config['resource_limits']['package']['cpu_seconds'] > 12000
            or config['resource_limits']['package']['disk_bytes'] > 5000000000
            or config['limits'].get('deadline_utc','missing') is not None
            or config['limits']['run']['memory_bytes']!=8000000000):
        raise ValueError('U4 rule budgets changed')
    root=Path(__file__).resolve().parents[3]
    sources=config['source_hashes']
    required={'src/trainer_harness/integration/planner.py','src/trainer_harness/integration/rounds.py',
              'src/trainer_harness/integration/u3_v2.py','src/trainer_harness/integration/dsh_loop.py',
              'src/trainer_harness/integration/dsh_platform.py','src/trainer_harness/runtime/store.py',
              'src/trainer_harness/runtime/budget.py','src/trainer_harness/integration/u2_compare.py'}
    if not required.issubset(sources): raise ValueError('rule source identity incomplete')
    for name,sha in sources.items():
        path=(root/name).resolve(strict=True)
        if not path.is_relative_to(root) or file_digest(path)!=sha:
            raise ValueError('rule source bytes changed')
    plan=_read_ref(config['replay_plan']); initial=plan['tasks'][task]
    if initial['initial_checkpoint_sha256']!=BASELINES[task] or file_digest(initial['initial_checkpoint'])!=BASELINES[task]:
        raise ValueError('rule parent differs from official baseline')
    if digest([visible_round(plan,task,r) for r in range(1,11)]) != config['releases_sha256']:
        raise ValueError('rule releases changed')
    if _read_ref(config['gate_ref']) != json.loads(_POLICY_JSON) or config['gate_config'] != json.loads(_POLICY_JSON):
        raise ValueError('rule gate changed')
    measurement=_read_ref(config['measurement_source_ref'])
    if config['task_budgets']!={task:measurement['task_budgets'][task]}:
        raise ValueError('rule measurements changed')
    budget=config['task_budgets'][task]
    bind_budget(budget['phases'],config['limits']['run'],budget['measurement_refs'],budget.get('bounds_kind','raw'))
    for key in ('database','python_executable'):
        if not Path(config[key]).is_file(): raise ValueError('missing '+key)
    if not Path(config['source_root']).is_dir() or Path(config['output_dir']).exists():
        raise ValueError('missing input or output exists')
    matrix=_read_ref(config['matrix_ref'])
    expected=make_u4_matrix(matrix['episodes'],matrix['rule_runs'],h0_sha256=matrix['h0_sha256'],f_sha256=matrix['f_sha256'])
    if any(matrix.get(k)!=v for k,v in expected.items()): raise ValueError('rule matrix changed')
    rules=matrix['rule_runs']
    entry=next((r for r in rules if r['task']==task and r['run_id']==config['run_id']),None)
    if entry and memory_accounting_mode(entry) != memory_accounting_mode(config['limits']):
        raise ValueError('rule matrix memory accounting mismatch')
    contract_sha=rule_contract_digest(config)
    if (not entry or entry['rule_contract_sha256']!=contract_sha
            or entry.get('initial_parent_sha256')!=initial['initial_checkpoint_sha256']
            or entry.get('releases_sha256')!=config['releases_sha256']
            or entry.get('gate_sha256')!=config['gate_ref']['sha256']):
        raise ValueError('frozen rule identity differs')
    expected_scope=[r['run_id'] for r in rules]+[e['run_id'] for e in matrix['episodes']]
    if config['package_run_ids']!=expected_scope: raise ValueError('rule package scope changed')
    manifest=config['run_manifest_template']
    if manifest['runtime'].get('rule_contract_sha256')!=contract_sha:
        raise ValueError('rule manifest identity changed')
    con=sqlite3.connect(Path(config['database']).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        if con.execute('SELECT 1 FROM runs WHERE run_id=?',(config['run_id'],)).fetchone():
            raise ValueError('existing rule run requires reconciliation')
        from trainer_harness.runtime._common import stable_id
        for prior in ([] if preparation else rules[:rules.index(entry)]):
            ep=stable_id('episode',[prior['run_id'],prior['task']])
            rows=con.execute('SELECT round_id,state FROM rounds WHERE episode_id=? ORDER BY round_id',(ep,)).fetchall()
            if len(rows)!=10 or any(row[0]!=i or row[1]!='submitted' for i,row in enumerate(rows,1)):
                raise ValueError('prior R track incomplete')
            for rid in range(1,11):
                out=con.execute('SELECT status FROM outbox WHERE episode_id=? AND round_id=?',(ep,rid)).fetchone()
                res=con.execute('SELECT status,unknown_json FROM reservations WHERE episode_id=? AND round_id=?',(ep,rid)).fetchone()
                if not out or out[0]!='active' or not res or res[0]!='settled' or res[1] is None or json.loads(res[1])!={}: 
                    raise ValueError('prior R track unsettled')
    finally: con.close()
    return plan


def prepare_stage_config(spec):
    """Bind a Root-supplied stage specification to actual local bytes."""
    import copy, hashlib
    from trainer_harness.dataflow.api import visible_round
    from trainer_harness.integration.dsh_loop import request_policy
    from trainer_harness.integration.u2_compare import _read_ref
    c=copy.deepcopy(spec)
    root=Path(__file__).resolve().parents[3]
    required=('integration/u3_v2.py','integration/dsh_loop.py','integration/dsh_platform.py',
              'dsh/backend.py','dsh_tools/service.py','memory/u3_history.py','runtime/dsh_gateway.py',
              'runtime/dsh_metering.py','integration/u2_compare.py','evaluation/u2_views.py',
              'evaluation/summary.py','runtime/dsh_budget.py','runtime/budget.py','runtime/store.py',
              'tracking/offline.py','integration/attempts.py','integration/rounds.py','integration/u3_container.py')
    if c.get('runtime_envelope_ref') or c.get('sdk_cache'):
        required += ('executor/resources.py', 'integration/measurement.py', 'integration/budget_binding.py')
    def sha(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        return h.hexdigest()
    c['source_hashes']={'src/trainer_harness/'+rel:sha(root/'src/trainer_harness'/rel) for rel in required}
    plugin=root/'plugins/industrial-harness'
    c['native_plugin']={'version':'u3-native-v1','bundle_sha256':sha(plugin/'cordis.patch.yml'),
                        'plugin_sha256':sha(plugin/'index.mjs')}
    plan=_read_ref(c['replay_plan']); task=c['tasks'][0]
    c['releases_sha256']=digest([visible_round(plan,task,r) for r in range(1,c['rounds']+1)])
    c['request_policy']=request_policy(layered=True,stage=True)
    if c.get('history_arm')=='H1':
        c['history_manifest_sha256']=__import__('trainer_harness.memory.u3_history',fromlist=['digest']).digest(c['history_manifest'])
    m=c['run_manifest_template']
    m['run_id']=c['run_id']
    for optional in ('runtime_envelope_ref', 'sdk_cache'):
        if optional in c: m['runtime'][optional]=copy.deepcopy(c[optional])
    m['runtime']['task_ids']=c['tasks']
    m['runtime']['quotas']={'industrial':copy.deepcopy(c['limits']),'model':copy.deepcopy(c['model_limits'])}
    m['runtime']['source_hashes']=copy.deepcopy(c['source_hashes'])
    m['runtime']['stage_version']='u3-v2'
    m['runtime']['method_id']=c['method_id']
    m['runtime'].pop('comparison_version',None)
    m['runtime']['native_plugin']=copy.deepcopy(c['native_plugin'])
    m['runtime']['matrix_ref']=copy.deepcopy(c['matrix_ref'])
    m['runtime']['actual_provider']=copy.deepcopy(c['provider'])
    m['trainer'].update(provider=c['provider_profile'],endpoint=c['provider']['endpoint'],
        model_id=c['provider']['model'],context_window=c['provider']['context_size'],max_tokens=1024,thinking=False,
        request_policy=copy.deepcopy(c['request_policy']),provider_patch_sha256=c['provider_patch_sha256'])
    m['trainer']['model_revision']={'value':None,'reason':'remote process and model file identity are unverified'}
    m['industrial']['tasks'][task]['initial_checkpoint_sha256']=plan['tasks'][task]['initial_checkpoint_sha256']
    m['policy']['gate_config']['sha256']=c['gate_ref']['sha256']
    m['policy']['platform_adapter']['sha256']=c['source_hashes']['src/trainer_harness/integration/dsh_platform.py']
    m['policy']['budget_config']={'version':'u3-v2', 'sha256':digest({'limits':c['limits'],
        'model':c['model_limits'],'training':c['training_limits'],'resources':c['resource_limits'],'matrix':c['matrix_ref']})}
    m['policy']['request_policy']={'version':c['request_policy']['version'],'sha256':digest(c['request_policy'])}
    m['policy']['policy_bundle']={'version':'u3-v2','sha256':c['source_hashes']['src/trainer_harness/integration/u3_v2.py']}
    m['versions']['industrial']={'version':'released-L-v1','sha256':c['replay_plan']['sha256']}
    if c.get('history_arm') == 'H1':
        m['experience']['snapshot']={'version':'u3-history-v1','sha256':c['history_manifest_sha256']}
        m['experience']['max_entries']=3
        m['versions']['experience']=copy.deepcopy(m['experience']['snapshot'])
    else:
        unknown={'value':None,'reason':'no added U3 historical cases'}
        m['experience']['snapshot']={'version':'h0-existing','sha256':unknown}
        m['versions']['experience']=copy.deepcopy(m['experience']['snapshot'])
    m['versions']['harness']={'version':'u3-v2','sha256':c['source_hashes']['src/trainer_harness/integration/dsh_loop.py']}
    m['environment']['code']=copy.deepcopy(m['versions']['harness'])
    # Prove all invariants before emitting a purported executable config.
    validate_stage_config(c, preparation=True)
    return c


def opaque_binding_from_files(*, props_path, identity_path, expected_identity_sha256, expected_props_sha256):
    """Bind a Root-owned observed capability snapshot and revocable state file.

    The state is reread for each count and generation; it is not remote model
    process attestation. Root must own and be able to replace/revoke this file.
    """
    import hashlib, json
    from trainer_harness.runtime.dsh_metering import OpaqueServiceBinding
    props_path, identity_path = Path(props_path), Path(identity_path)
    raw = identity_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_identity_sha256:
        raise ValueError('Root binding identity hash mismatch')
    props_raw = props_path.read_bytes()
    if hashlib.sha256(props_raw).hexdigest() != expected_props_sha256:
        raise ValueError('Root props snapshot hash mismatch')
    identity = json.loads(raw)
    def observe():
        return json.loads(identity_path.read_bytes())
    return OpaqueServiceBinding(props_raw=props_raw, identity=identity, observe=observe)

def main(argv=None):
    import argparse, hashlib, json, sys
    from trainer_harness.integration.dsh_loop import run_loop, run_u4_rule
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] == 'rule-contract':
        parser=argparse.ArgumentParser(description='Prepare a pre-matrix rule spec and its identity')
        parser.add_argument('--spec',required=True)
        parser.add_argument('--output',required=True)
        options=parser.parse_args(actual[1:])
        config=prepare_rule_spec(json.loads(Path(options.spec).read_bytes()))
        raw=(json.dumps(config,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        with Path(options.output).open('xb') as stream: stream.write(raw)
        print(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'rule_contract_sha256':rule_contract_digest(config)},sort_keys=True))
        return 0
    if actual and actual[0] == 'make-config':
        parser=argparse.ArgumentParser(description='Validate and freeze one stage config')
        parser.add_argument('--spec',required=True)
        parser.add_argument('--output',required=True)
        options=parser.parse_args(actual[1:])
        source=json.loads(Path(options.spec).read_bytes())
        if source.get('method_id') == 'R':
            config=prepare_rule_spec(source)
            config['run_manifest_template']['runtime']['rule_contract_sha256']=rule_contract_digest(config)
            validate_rule_config(config, preparation=True)
        else:
            config=prepare_stage_config(source)
        raw=(json.dumps(config,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        with Path(options.output).open('xb') as stream: stream.write(raw)
        print(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},sort_keys=True))
        return 0
    if actual and actual[0] == 'make-matrix':
        parser = argparse.ArgumentParser(description='Freeze U3 or U4 episode matrix')
        parser.add_argument('--spec', required=True)
        parser.add_argument('--output', required=True)
        options=parser.parse_args(actual[1:])
        spec=json.loads(Path(options.spec).read_bytes())
        if spec.get('stage') == 'U3':
            matrix=make_u3_matrix(spec['episodes'],with_history=spec.get('with_history',True))
        elif spec.get('stage') == 'U4':
            matrix=make_u4_matrix(spec['episodes'],spec['rule_runs'],h0_sha256=spec['h0_sha256'],f_sha256=spec['f_sha256'])
        else:
            raise ValueError('unsupported matrix stage')
        raw=(json.dumps(matrix,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        with Path(options.output).open('xb') as stream: stream.write(raw)
        print(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},sort_keys=True))
        return 0
    if actual and actual[0] == 'map-plan':
        parser = argparse.ArgumentParser(description='Create a content-verified portable replay manifest')
        parser.add_argument('--plan', required=True)
        parser.add_argument('--plan-sha256', required=True)
        parser.add_argument('--content-map', required=True)
        parser.add_argument('--input-root', required=True)
        parser.add_argument('--output', required=True)
        options = parser.parse_args(actual[1:])
        raw = Path(options.plan).read_bytes()
        if hashlib.sha256(raw).hexdigest() != options.plan_sha256:
            raise ValueError('original replay manifest hash changed')
        mapped = map_replay_plan(json.loads(raw), json.loads(Path(options.content_map).read_bytes()),
                                 input_root=options.input_root)
        result = (json.dumps(mapped, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
        with Path(options.output).open('xb') as stream:
            stream.write(result)
        print(json.dumps({'sha256':hashlib.sha256(result).hexdigest(), 'bytes':len(result)}, sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(description='U3 trusted stage entrypoint')
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--binding-state')
    parser.add_argument('--binding-sha256')
    parser.add_argument('--props')
    parser.add_argument('--props-sha256')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--continue-episode', action='store_true')
    parser.add_argument('--pause-after', type=int)
    args = parser.parse_args(actual)
    raw = Path(args.config).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.config_sha256:
        raise ValueError('prepared configuration hash mismatch')
    config = json.loads(raw)
    if config.get('method_id') == 'R':
        if args.continue_episode or args.pause_after is not None:
            raise ValueError('rule continuation requires reconciliation')
        validate_rule_config(config)
        if args.preflight:
            print(json.dumps({'status':'preflight_ok','run_id':config['run_id']},sort_keys=True))
            return 0
        result=run_u4_rule(config,config_path=args.config)
        print(json.dumps(result,ensure_ascii=False,sort_keys=True))
        return 0
    if not all((args.binding_state,args.binding_sha256,args.props,args.props_sha256)):
        raise ValueError('Root binding and props arguments required for model stage')
    binding = opaque_binding_from_files(props_path=args.props, identity_path=args.binding_state,
        expected_identity_sha256=args.binding_sha256, expected_props_sha256=args.props_sha256)
    identity = binding.require_current()
    provider = config['provider']
    if (identity['provider_profile'] != config['provider_profile'] or identity['model_alias'] != provider['model']
            or identity['build'] != provider['build_info'] or identity['context'] != provider['context_size']
            or identity['template_sha256'] != provider['template_sha256']):
        raise ValueError('binding differs from frozen provider contract')
    validate_stage_config(config, continuation=args.continue_episode)
    if args.preflight:
        print(json.dumps({'status':'preflight_ok', 'run_id':config['run_id']}, sort_keys=True))
        return 0
    result = run_loop(config, config_path=args.config, metering_binding=binding,
                      continuation=args.continue_episode, pause_after=args.pause_after)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
