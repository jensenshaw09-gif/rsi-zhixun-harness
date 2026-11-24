"""U2 comparison helpers that use the existing RunStore as authority."""
from __future__ import annotations

import json

from trainer_harness.runtime._common import digest


def training_attempts(store, *, package_run_ids, episode_id, round_id):
    """Count admitted execute intents, including failed and unknown effects.

    The executor defines operation identity as (episode, round, operation,
    operation_id); e.g. it uses operation_id='train' in multiple rounds. A
    result is evidence of outcome, never a prerequisite for charging an intent.
    Legacy attempts rows are deliberately unsupported and block this calculation.
    """
    if (not isinstance(package_run_ids, (list, tuple, set)) or not package_run_ids
            or any(not isinstance(x, str) or not x for x in package_run_ids)
            or not isinstance(episode_id, str) or not episode_id
            or type(round_id) is not int or round_id < 1):
        raise ValueError('bound scope identities required')
    c = store.connection
    if c.execute('SELECT 1 FROM attempts LIMIT 1').fetchone():
        raise ValueError('legacy attempts exist; reconcile identities before accounting')
    rows = c.execute("SELECT event_json,event_sha256 FROM events WHERE "
                     "json_extract(event_json,'$.type') IN "
                     "('integration_attempt_intent','integration_attempt_result')").fetchall()
    intents, results = {}, {}
    for row in rows:
        event = json.loads(row[0])
        if digest(event) != row[1]:
            raise ValueError('executor event hash mismatch')
        typ = event.get('type')
        if typ == 'integration_attempt_intent' and event.get('operation') != 'execute':
            continue
        if typ == 'integration_attempt_result':
            if not isinstance(event.get('event_id'), str):
                raise ValueError('invalid executor result identity')
            results[event['event_id']] = event
            continue
        ep, rid, opid = (event.get(k) for k in ('episode_id', 'round_id', 'operation_id'))
        if not isinstance(ep, str) or not ep or type(rid) is not int or rid < 1 or not isinstance(opid, str) or not opid:
            raise ValueError('invalid executor event identity')
        key = (ep, rid, opid)
        if key in intents and intents[key] != event:
            raise ValueError('conflicting executor identity')
        intents[key] = event
    details = []
    for key, event in intents.items():
        ep, rid, opid = key
        expected = 'integration-attempt-' + digest([ep, rid, 'execute', opid])
        if event.get('event_id') != expected + '-intent':
            raise ValueError('execute intent identity mismatch')
        row = c.execute('SELECT run_id FROM episodes WHERE episode_id=?', (ep,)).fetchone()
        if not row:
            raise ValueError('executor intent has no episode')
        result = results.get(expected + '-result')
        if result is not None and (result.get('episode_id'), result.get('round_id'), result.get('operation_id')) != key:
            raise ValueError('executor result identity mismatch')
        outcome = result.get('result') if result else None
        if outcome is not None and not isinstance(outcome, dict):
            raise ValueError('invalid executor result')
        history = ((outcome or {}).get('artifact_manifest') or {}).get('history')
        if history is not None and not isinstance(history, dict):
            raise ValueError('invalid executor history')
        details.append({'episode_id': ep, 'round_id': rid, 'operation_id': opid,
                        'run_id': row[0], 'intent_event_id': event['event_id'],
                        'result_event_id': result.get('event_id') if result else None,
                        'result_status': (outcome or {}).get('status', 'unknown'),
                        'history_sha256': history.get('sha256') if history else None,
                        'history_status': history.get('status') if history else 'unknown'})
    details.sort(key=lambda x: (x['episode_id'], x['round_id'], x['operation_id']))
    scoped = [x for x in details if x['run_id'] in package_run_ids]
    return {'global': len(details), 'package': len(scoped),
            'episode': sum(x['episode_id'] == episode_id for x in scoped),
            'round': sum(x['episode_id'] == episode_id and x['round_id'] == round_id for x in scoped),
            'attempts': details}

# U2 keeps all business authority in RunStore; these adapters only enforce the
# existing package/project bounds at their original admission points.
from pathlib import Path
import math
from trainer_harness.runtime.store import RunStore
from trainer_harness.runtime.budget import BudgetLedger

VERSION = 'u2-compare-v1'
PROFILES = {'local18080': (18080, 16384), 'cloud18081': (18081, 172032)}


class CompareRunStore(RunStore):
    def __init__(self, path, config):
        self.compare_config = config
        super().__init__(path)

    def append_event(self, event):
        if event.get('type') != 'integration_attempt_intent' or event.get('operation') != 'execute':
            return super().append_event(event)
        # invoke_once already owns BEGIN IMMEDIATE. Nesting retains the same
        # writer lock through counting and the original executor intent insert.
        with self.transaction():
            old = self.connection.execute('SELECT 1 FROM events WHERE event_id=?', (event['event_id'],)).fetchone()
            if not old:
                cfg = self.compare_config
                used = training_attempts(self, package_run_ids=cfg['package_run_ids'],
                    episode_id=event['episode_id'], round_id=event['round_id'])
                for scope, cap in cfg['training_limits'].items():
                    if used[scope] >= cap:
                        raise ValueError(scope + ' training attempt cap exhausted; no execute intent admitted')
            return super().append_event(event)


class CompareBudgetLedger(BudgetLedger):
    def __init__(self, store, config):
        self.compare_config = config
        super().__init__(store, config['limits'])

    def _remaining(self, run_id, episode_id, round_id):
        result = super()._remaining(run_id, episode_id, round_id)
        cfg = self.compare_config
        rows = self.store.connection.execute('SELECT run_id,estimate_json,actual_json,unknown_json,status FROM reservations').fetchall()
        for scope, caps in cfg['resource_limits'].items():
            selected = rows if scope == 'global' else [r for r in rows if r[0] in cfg['package_run_ids']]
            available = {}
            for dim, cap in caps.items():
                if dim == 'memory_bytes':
                    continue  # simultaneous per-process bound stays in original ledger
                charge, unknown = 0, False
                for _, est, actual, pending, status in selected:
                    act = json.loads(actual) if actual else {}
                    unk = json.loads(pending) if pending else {}
                    charge += act.get('amounts', {}).get(dim, 0)
                    if status in ('reserved', 'fused'):
                        charge += json.loads(est)['amounts'].get(dim, 0)
                    elif dim in unk:
                        bound = unk[dim].get('upper_bound')
                        if bound is None: unknown = True
                        else: charge += bound
                available[dim] = None if unknown else max(0, cap - charge)
                current = result['available'].get(dim, available[dim])
                result['available'][dim] = None if current is None or available[dim] is None else min(current, available[dim])
            result['scopes'][scope] = {'limits': caps, 'available': available}
        return result


def compare_context(store, run, episode, rid, prepared, config, plan, prediction, output_dir):
    from trainer_harness.integration.dsh_loop import completed_feedback
    from trainer_harness.evaluation.summary import summarize
    from trainer_harness.evaluation.u2_views import build_views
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
    if allocation is not None:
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
    views = build_views(task, summary, prediction, prepared['selection_manifest'], feedback, budget,
        {'round_id':rid,'parent_checkpoint_sha256':prepared['parent']['sha256']})
    payload = {'task_id':task,'released_summary':views['overview'],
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
    return {'contract_version':'dsh-control-v1','run_id':run,'episode_id':episode,'round_id':rid,
        'request_id':stable_id('request',[run,rid]),'operation_id':stable_id('operation',[run,rid]),
        'payload':payload,'payload_sha256':digest(payload)}


def _read_ref(ref):
    from trainer_harness.dataflow.api import digest as file_digest
    if file_digest(ref['path']) != ref['sha256']:
        raise ValueError('source reference hash mismatch: ' + ref['path'])
    return json.loads(Path(ref['path']).read_text(encoding='utf-8-sig'))


def package_budget_envelope(binding, *, common=None, config=None):
    """Only the explicit Root028 transfer permits prospective U2 26/13."""
    ref = binding.get('budget_transfer_ref')
    calls, trains = 24, 12
    if ref is not None:
        transfer = _read_ref(ref)
        expected = {'inference_attempts':26,'tokens':230400,'industrial_train_attempts':13}
        change = transfer.get('prospective_package_transfer', {})
        if (transfer.get('id') != 'DSH-budget-adjustment-028'
                or change.get('U2_before') != {'inference_attempts':24,'tokens':230400,'industrial_train_attempts':12}
                or change.get('U2_after') != expected
                or change.get('U3_after') != {'inference_attempts':22,'tokens':230400,'industrial_train_attempts':11}
                or change.get('U3_before') != {'inference_attempts':24,'tokens':230400,'industrial_train_attempts':12}
                or transfer.get('global_caps_unchanged') != {'inference_attempts':300,'tokens':2000000,
                    'industrial_train_attempts':220,'cpu_seconds':18000,'new_disk_bytes':10000000000,'metadata':1000}
                or transfer.get('U2_resource_caps_unchanged') != {'cpu_seconds':1200,'new_disk_bytes':1000000000}):
            raise ValueError('exact Root028 package transfer required')
        calls, trains = 26, 13
    for frozen in (common, config):
        if frozen is not None and frozen.get('budget_transfer_ref') != ref:
            raise ValueError('Root package transfer reference changed')
    return calls, trains


def model_episode_allocations(binding, *, common=None, config=None, connection=None):
    """Root-declared effective scheduling allowances, not replacement ledger caps."""
    allocation = binding.get('model_episode_allocations')
    if allocation is not None and (not isinstance(allocation, dict) or set(allocation) != set('ABC')
            or any(type(v) is not int or not 3 <= v <= 6 for v in allocation.values())):
        raise ValueError('effective episode allocations require all ABC integers3..6')
    for frozen in (common, config):
        if frozen is not None and frozen.get('model_episode_allocations') != allocation:
            raise ValueError('Root effective episode allocation changed')
    if allocation is not None:
        total = sum(allocation[x['task_id']] for x in binding['matrix_in_order'])
        historical = binding.get('historical_package_run_ids', [])
        prior = 0
        if connection is not None and historical:
            placeholders = ','.join('?' for _ in historical)
            prior = connection.execute('SELECT count(*) FROM dsh_model_attempts WHERE project_id=? AND package_id=? '
                'AND run_id IN (' + placeholders + ')', (binding['project_id'], binding['package_id'], *historical)).fetchone()[0]
        if total + prior > package_budget_envelope(binding)[0]:
            raise ValueError('effective six-episode allocations plus historical attempts exceed package24')
    return allocation


def package_run_scope(binding, *, common=None, config=None):
    """Only Root's hash-bound declaration may extend the six current runs."""
    import re
    current = [x['run_id'] for x in binding['matrix_in_order']]
    historical = binding.get('historical_package_run_ids', [])
    if (not isinstance(historical, list) or any(not isinstance(x, str) or
            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', x) or x == 'V'
            for x in current + historical) or len(set(current + historical)) != len(current + historical)):
        raise ValueError('unique disjoint declared historical/current run identities required')
    scope = historical + current
    if config is not None and 'package_run_ids' not in config:
        raise ValueError('package run scope required')
    for frozen in (common, config):
        if frozen is not None and (frozen.get('historical_package_run_ids', []) != historical
                or frozen.get('package_run_ids', current) != scope):
            raise ValueError('package historical/current run scope changed')
    return scope


def _validate_historical_run_identity(connection, binding):
    for run in binding.get('historical_package_run_ids', []):
        row = connection.execute('SELECT manifest_json,manifest_sha256 FROM runs WHERE run_id=?', (run,)).fetchone()
        if not row or digest(json.loads(row[0])) != row[1] or json.loads(row[0]).get('run_id') != run:
            raise ValueError('historical run missing or manifest identity changed')
        identities = connection.execute('SELECT DISTINCT project_id,package_id FROM dsh_model_attempts WHERE run_id=?', (run,)).fetchall()
        if not identities or any(tuple(x) != (binding['project_id'], binding['package_id']) for x in identities):
            raise ValueError('historical run has no matching original package ledger identity')


def validate_compare_config(config):
    """Offline validation of frozen U2 inputs, preserving U1's separate contract."""
    from trainer_harness.integration.dsh_loop import build_execution_manifest, request_policy, _DIMS
    from trainer_harness.integration.budget_binding import bind_budget
    from trainer_harness.dataflow.api import digest as file_digest, visible_round
    from trainer_harness.executor.checkpoint import BASELINES
    from trainer_harness.dsh.backend import _provider_patch, _native_layout
    import sqlite3
    if config.get('comparison_version') != VERSION or config.get('method_id') not in ('N','D'):
        raise ValueError('frozen comparison version/method required')
    tasks=config.get('tasks')
    if not isinstance(tasks,list) or len(tasks)!=1 or tasks[0] not in ('A','B','C'):
        raise ValueError('one ABC task per independent episode required')
    task=tasks[0]
    if (config.get('schema_version')!=1 or config.get('rounds')!=2 or config.get('protocol')!='L'
            or config.get('seed')!=42 or config.get('optimizer')!='Adam' or config.get('max_trains')!=2
            or config.get('request_cap')!=9600 or config.get('metadata_limit')!=1000):
        raise ValueError('frozen round/protocol/request policy changed')
    binding=_read_ref(config['source_binding'])
    common=_read_ref(config['matrix_ref'])
    expected_order=[(m,t) for t in 'ABC' for m in ('N','D')]
    if [(x['method_id'],x['task_id']) for x in common['matrix_in_order']]!=expected_order or common['matrix_in_order']!=binding['matrix_in_order']:
        raise ValueError('frozen six-episode order changed')
    item=[x for x in common['matrix_in_order'] if (x['method_id'],x['task_id'])==(config['method_id'],task)][0]
    if any(config[k]!=item[k] for k in ('run_id','output_dir','rounds')):
        raise ValueError('frozen run/output identity changed')
    if any(config[k]!=binding[k] for k in ('database','project_id','package_id')):
        raise ValueError('shared accounting identity changed')
    package_run_scope(binding, common=common, config=config)
    model_episode_allocations(binding, common=common, config=config)
    profile=config['provider_profile']
    if profile not in PROFILES: raise ValueError('unsupported provider profile')
    port,window=PROFILES[profile]
    provider=config['provider']
    if (provider!=common['provider'] or provider!=binding['provider']
            or provider['endpoint']!='http://127.0.0.1:'+str(port)+'/v1'
            or provider['context_size']!=window or provider['model']!='bonsai2-heretic-27b'
            or config['upstream']!=provider['endpoint'] or config['model']!=provider['model']):
        raise ValueError('actual provider identity mismatch')
    patch=_provider_patch({'provider_profile':profile})
    if config['provider_patch_sha256']!=file_digest(patch): raise ValueError('SDK descriptor changed')
    calls,trains=package_budget_envelope(binding, common=common, config=config)
    limits=config['model_limits']
    if limits!={'project':{'attempts':300,'tokens':2000000},'package':{'attempts':calls,'tokens':230400},
               'episode':{'attempts':6,'tokens':57600},'round':{'attempts':3,'tokens':28800}}:
        raise ValueError('shared model caps changed')
    if config['training_limits']!={'global':220,'package':trains,'episode':2,'round':1}:
        raise ValueError('training caps changed')
    if config['resource_limits']!={'global':{'cpu_seconds':18000,'disk_bytes':10000000000},
                                  'package':{'cpu_seconds':1200,'disk_bytes':1000000000}}:
        raise ValueError('shared industrial caps changed')
    if (config['limits']!={'run':{'cpu_seconds':1200,'disk_bytes':1000000000,'memory_bytes':8000000000,'wall_seconds':3600},
                          'deadline_utc':binding['deadline']}):
        raise ValueError('industrial cap/deadline changed')
    for k in ('python_executable','sdk_python','database'):
        if not Path(config[k]).is_file(): raise ValueError('missing '+k)
    if Path(config['python_executable']).resolve()==Path(config['sdk_python']).resolve() or not Path(config['source_root']).is_dir():
        raise ValueError('separate actual industrial/SDK environments required')
    plan=_read_ref(config['replay_plan'])
    if common['replay_plan']!=config['replay_plan']: raise ValueError('common release sequence changed')
    initial=plan['tasks'][task]
    if initial['initial_checkpoint_sha256']!=BASELINES[task] or file_digest(initial['initial_checkpoint'])!=BASELINES[task]:
        raise ValueError('original official checkpoint changed')
    releases=[visible_round(plan,task,rid) for rid in (1,2)]
    if digest(releases)!=common['releases_sha256'][task] or common['initial_checkpoints'][task]!=BASELINES[task]:
        raise ValueError('frozen initial state or release order changed')
    if any(x.get('protocol')!='L' or x['train_manifest']['rows']<1 or x['selection_manifest']['rows']<1 for x in releases):
        raise ValueError('invalid released batches')
    source=_read_ref(config['measurement_source_ref'])
    if config['task_budgets']!={task:source['task_budgets'][task]}: raise ValueError('raw measurements changed')
    budget=config['task_budgets'][task]
    bind_budget(budget['phases'],config['limits']['run'],budget['measurement_refs'],budget.get('bounds_kind','raw'))
    gate=_read_ref(config['gate_ref'])
    from trainer_harness.evaluation.api import _POLICY_JSON
    if gate!=json.loads(_POLICY_JSON) or config['gate_config']!=gate: raise ValueError('original gate changed')
    root=Path(__file__).resolve().parents[3]
    required_sources={'src/trainer_harness/dsh/backend.py','src/trainer_harness/integration/dsh_loop.py',
        'src/trainer_harness/integration/dsh_platform.py','src/trainer_harness/integration/u2_compare.py',
        'src/trainer_harness/planner/u2_n_backend.py','src/trainer_harness/evaluation/u2_views.py',
        'src/trainer_harness/evaluation/summary.py','src/trainer_harness/dsh_tools/service.py',
        'src/trainer_harness/runtime/dsh_gateway.py','src/trainer_harness/runtime/dsh_budget.py',
        'src/trainer_harness/tracking/offline.py','src/trainer_harness/integration/attempts.py','src/trainer_harness/integration/rounds.py'}
    if set(config['source_hashes'])!=required_sources or config['source_hashes']!=common['source_hashes'] or any(file_digest(root/p)!=sha for p,sha in config['source_hashes'].items()):
        raise ValueError('joined implementation source binding changed')
    from trainer_harness.dsh import backend
    expected_prompt={'version':backend.U2_PROMPT_VERSION,'backend_sha256':file_digest(backend.__file__),
        'schema_source_sha256':file_digest(root/'src/trainer_harness/dsh_tools/service.py')}
    if config['backend_prompt']!=expected_prompt or config['request_policy']!=request_policy(layered=True):
        raise ValueError('actual prompt or trusted request policy differs')
    manifest=build_execution_manifest(config)
    if (manifest['run_id']!=config['run_id'] or manifest['runtime']['task_ids']!=tasks
            or manifest['industrial']['tasks']!={task:source['run_manifest']['industrial']['tasks'][task]}
            or manifest['runtime']['quotas']!={'industrial':config['limits'],'model':limits}
            or manifest['trainer']['endpoint']!=provider['endpoint']
            or manifest['trainer']['provider']!=profile
            or manifest['trainer']['model_id']!=provider['model']
            or manifest['trainer']['context_window']!=window
            or manifest['trainer']['provider_patch_sha256']!=config['provider_patch_sha256']
            or manifest['trainer']['thinking'] is not False
            or manifest['trainer']['max_tokens']!=1024
            or manifest['trainer']['sampler']!=request_policy(layered=True)['sampler']
            or manifest['trainer']['backend_prompt']!=config['backend_prompt']
            or manifest['policy']['budget_config']['sha256']!=digest({'limits':config['limits'],'model':limits,
                'training':config['training_limits'],'resources':config['resource_limits'],'matrix':config['matrix_ref']})
            or manifest['policy']['platform_adapter']['sha256']!=file_digest(root/'src/trainer_harness/integration/dsh_platform.py')
            or manifest['versions']['harness']['sha256']!=file_digest(root/'src/trainer_harness/integration/dsh_loop.py')):
        raise ValueError('manifest differs from actual source/provider/budgets')
    c=sqlite3.connect(Path(config['database']).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        _validate_historical_run_identity(c, binding)
        model_episode_allocations(binding, common=common, config=config, connection=c)
        row=c.execute('SELECT caps_json,metadata_limit FROM dsh_project_budget WHERE project_id=?',(config['project_id'],)).fetchone()
        if not row or json.loads(row[0])!=limits['project'] or row[1]!=1000: raise ValueError('shared project caps mismatch')
        if not c.execute('SELECT 1 FROM dsh_import_reconciliations WHERE project_id=?',(config['project_id'],)).fetchone(): raise ValueError('Root reconciliation required')
        if c.execute('SELECT 1 FROM runs WHERE run_id=?',(config['run_id'],)).fetchone(): raise ValueError('existing run; no replay')
        class ReadStore: connection=c
        counts=training_attempts(ReadStore(),package_run_ids=config['package_run_ids'],episode_id='preflight',round_id=1)
        if counts['global']<binding['training_prior']['count']: raise ValueError('prior executed training charges missing')
    finally: c.close()
    if Path(config['output_dir']).exists(): raise ValueError('existing output; no replay')
    if config['method_id']=='D': _native_layout(Path(config['output_dir'])/'s1')
    return plan


def freeze_configs(binding_ref, *, base_config=None, output_dir=None):
    """Prepare six immutable configurations, without opening a writable ledger.

    Run once after final source bytes are fixed. This performs no inference or
    industrial effect. Relative matrix refs remain usable after scoped merge.
    """
    import copy
    from datetime import datetime, timezone
    from trainer_harness.dataflow.api import digest as file_digest, visible_round
    from trainer_harness.integration.dsh_loop import request_policy, TURN_POLICY_VERSION
    from trainer_harness.dsh import backend
    binding=_read_ref(binding_ref)
    package_runs=package_run_scope(binding)
    calls,trains=package_budget_envelope(binding)
    allocation=model_episode_allocations(binding)
    if allocation is not None:
        import sqlite3
        connection=sqlite3.connect(Path(binding['database']).resolve().as_uri()+'?mode=ro',uri=True)
        try:
            model_episode_allocations(binding, connection=connection)
        finally:
            connection.close()
    root=Path(__file__).resolve().parents[3]
    output=Path(output_dir) if output_dir else root/'configs/dsh-upgrade/u2/compare'
    if output.resolve() != (root/'configs/dsh-upgrade/u2/compare').resolve():
        raise ValueError('versioned configurations belong only in compare scope')
    source_ref={'path':'configs/inner/replay/main.json','sha256':file_digest(root/'configs/inner/replay/main.json')}
    source=_read_ref(source_ref)
    base=copy.deepcopy(base_config) if base_config is not None else json.loads(Path('D:/dsh/u1a2-1114r7/prepared-config.json').read_text(encoding='utf-8-sig'))
    plan=_read_ref(source['replay_plan'])
    paths=['src/trainer_harness/dsh/backend.py','src/trainer_harness/integration/dsh_loop.py',
           'src/trainer_harness/integration/dsh_platform.py','src/trainer_harness/integration/u2_compare.py',
           'src/trainer_harness/planner/u2_n_backend.py','src/trainer_harness/evaluation/u2_views.py',
           'src/trainer_harness/evaluation/summary.py','src/trainer_harness/dsh_tools/service.py',
           'src/trainer_harness/runtime/dsh_gateway.py','src/trainer_harness/runtime/dsh_budget.py',
           'src/trainer_harness/tracking/offline.py','src/trainer_harness/integration/attempts.py','src/trainer_harness/integration/rounds.py']
    common={'historical_package_run_ids':binding.get('historical_package_run_ids', []),
            'package_run_ids':package_runs,'comparison_version':VERSION,'matrix_in_order':binding['matrix_in_order'], 'provider':binding['provider'],
            'source_binding':binding_ref,'source_hashes':{p:file_digest(root/p) for p in paths},
            'initial_checkpoints':{t:plan['tasks'][t]['initial_checkpoint_sha256'] for t in 'ABC'},
            'releases_sha256':{t:digest([visible_round(plan,t,r) for r in (1,2)]) for t in 'ABC'},
            'replay_plan':source['replay_plan'],'evolution':'same official starts and releases; own acknowledged active parent only',
            'training_prior':binding['training_prior'],'interpretation':'two-round outer implementation comparison; no long-run or industrial benefit claim'}
    if binding.get('budget_transfer_ref') is not None: common['budget_transfer_ref'] = binding['budget_transfer_ref']
    if allocation is not None: common['model_episode_allocations'] = allocation
    output.mkdir(parents=True,exist_ok=True)
    matrix=output/'matrix-v1.json'
    matrix.write_text(json.dumps(common,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    matrix_ref={'path':matrix.relative_to(root).as_posix(),'sha256':file_digest(matrix)}
    limits={'project':{'attempts':300,'tokens':2000000},'package':{'attempts':calls,'tokens':230400},
            'episode':{'attempts':6,'tokens':57600},'round':{'attempts':3,'tokens':28800}}
    profile=next((name for name,(port,window) in PROFILES.items()
        if binding['provider']['endpoint']=='http://127.0.0.1:'+str(port)+'/v1' and binding['provider']['context_size']==window), None)
    if profile is None: raise ValueError('binding provider profile unsupported')
    refs=[]
    for item in common['matrix_in_order']:
        task=item['task_id']; method=item['method_id']
        cfg={k:copy.deepcopy(base[k]) for k in ('python_executable','sdk_python','source_root','gate_ref','gate_config')}
        cfg.update(schema_version=1,comparison_version=VERSION,method_id=method,tasks=[task],rounds=2,
            protocol='L',seed=42,optimizer='Adam',max_trains=2,metadata_limit=1000,request_cap=9600,
            run_id=item['run_id'],output_dir=item['output_dir'],database=binding['database'],
            project_id=binding['project_id'],package_id=binding['package_id'],source_binding=binding_ref,
            matrix_ref=matrix_ref,package_run_ids=package_runs,
            historical_package_run_ids=common['historical_package_run_ids'],
            source_hashes=common['source_hashes'], provider=common['provider'],provider_profile=profile,
            provider_patch_sha256=file_digest(backend._provider_patch({'provider_profile':profile})),
            model=common['provider']['model'],upstream=common['provider']['endpoint'],model_limits=limits,
            training_limits={'global':220,'package':trains,'episode':2,'round':1},
            resource_limits={'global':{'cpu_seconds':18000,'disk_bytes':10000000000},'package':{'cpu_seconds':1200,'disk_bytes':1000000000}},
            limits={'run':{'cpu_seconds':1200,'disk_bytes':1000000000,'memory_bytes':8000000000,'wall_seconds':3600},'deadline_utc':binding['deadline']},
            replay_plan=source['replay_plan'],measurement_source_ref=source_ref,task_budgets={task:source['task_budgets'][task]},
            preparation={'prepared_at':datetime.now(timezone.utc).isoformat()},request_policy=request_policy(layered=True))
        if binding.get('budget_transfer_ref') is not None: cfg['budget_transfer_ref'] = binding['budget_transfer_ref']
        if allocation is not None: cfg['model_episode_allocations'] = allocation
        cfg['backend_prompt']={'version':backend.U2_PROMPT_VERSION,'backend_sha256':file_digest(backend.__file__),
            'schema_source_sha256':file_digest(root/'src/trainer_harness/dsh_tools/service.py')}
        m=copy.deepcopy(base['run_manifest_template'])
        m['run_id']=cfg['run_id'];m['runtime']={'task_ids':[task],'quotas':{'industrial':cfg['limits'],'model':limits},
            'capabilities':'shared original RunStore/executor; fixed provider; offline tracker',
            'unknowns':'external model compute and monetary costs unknown', 'actual_provider':cfg['provider'],
            'comparison_version':VERSION,'method_id':method,'source_hashes':common['source_hashes']}
        m['industrial']['tasks']={task:source['run_manifest']['industrial']['tasks'][task]}
        m['trainer'].update(provider=cfg['provider_profile'],endpoint=cfg['upstream'],adapter=method+' official backend through same CONTROL',
            sampler=request_policy(layered=True)['sampler'],temperature=0,top_p=1,request_seed=42,max_tokens=1024,
            backend_prompt=cfg['backend_prompt'],request_policy=request_policy(layered=True),provider_patch_sha256=cfg['provider_patch_sha256'],
            context_window=cfg['provider']['context_size'],thinking=False)
        m['policy']['platform_adapter']['sha256']=file_digest(root/'src/trainer_harness/integration/dsh_platform.py')
        m['policy']['budget_config']={'version':VERSION,'sha256':digest({'limits':cfg['limits'],'model':limits,
            'training':cfg['training_limits'],'resources':cfg['resource_limits'],'matrix':matrix_ref})}
        m['policy']['request_policy']={'version':request_policy(layered=True)['version'],'sha256':digest(request_policy(layered=True))}
        m['versions']['harness']={'version':VERSION,'sha256':file_digest(root/'src/trainer_harness/integration/dsh_loop.py')}
        m['environment']['code']=m['versions']['harness']
        cfg['run_manifest_template']=m
        path=output/(method+'-'+task+'-v1.json')
        path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        refs.append({'path':path.relative_to(root).as_posix(),'sha256':file_digest(path)})
    return refs
