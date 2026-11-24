"""WP06 planning with released data, durable reservation and real diagnosis."""
import json
from pathlib import Path
from trainer_harness.evaluation.verify import project_released_manifest
from trainer_harness.evaluation.summary import summarize
from trainer_harness.integration.attempts import invoke_once
from trainer_harness.integration.budget_binding import bind_budget
from trainer_harness.runtime._common import stable_id, digest
from trainer_harness.planner import plan, ContextCapacityBlocked
from trainer_harness.integration.wp06_budget import ModelBudget


def _history(store, run, episode, rid):
    history = []
    for previous in range(max(1,rid-3),rid):
        key=stable_id('evt',['round_evaluated',[episode,previous]])
        row=store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',(key,)).fetchone()
        if not row: raise ValueError('missing historical evaluation')
        event=json.loads(row[0])
        if digest(event) != row[1]: raise ValueError('historical evaluation hash mismatch')
        res=store.connection.execute('SELECT actual_json,unknown_json FROM reservations WHERE episode_id=? AND round_id=?',(episode,previous)).fetchone()
        if not res: raise ValueError('missing historical cost')
        payload=event['payload']
        context_row=store.connection.execute('SELECT event_json FROM events WHERE event_id=?',(stable_id('wp06-context',[episode,previous]),)).fetchone()
        prior_context=json.loads(context_row[0])['context'] if context_row else {}
        model_row=store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',(stable_id('wp06-model',[episode,previous]),)).fetchone()
        if not model_row: raise ValueError('missing previous model decision')
        model_event=json.loads(model_row[0])
        if digest(model_event) != model_row[1]: raise ValueError('previous model event hash mismatch')
        model_cost=store.connection.execute('SELECT actual_json,unknown_json,status FROM wp06_model_reservations WHERE run_id=? AND episode_id=? AND round_id=?',(run,episode,previous)).fetchone()
        if not model_cost or model_cost[2] != 'settled': raise ValueError('previous model cost not settled')
        history.append({'action':model_event['action'], 'model_usage':model_event.get('usage'), 'model_wall_seconds':model_event.get('wall_seconds'), 'model_cost':json.loads(model_cost[0]), 'model_event_sha256':model_row[1], 'parent_checkpoint_sha256':prior_context.get('parent_checkpoint_sha256'), 'diagnostic_metrics':prior_context.get('released_summary',{}).get('supervised_metrics'), 'round_id':previous,'parent_metrics':payload['parent'],'candidate_metrics':payload['candidate'],
                        'gate':payload['gate'],'cost':json.loads(res[0]) if res[0] else None,
                        'unknown_cost':json.loads(res[1]) if res[1] else {}, 'evaluation_event_sha256':row[1]})
    return history



def preplan(store, ledger, run, episode, task, rid, prepared, config, root, plan_ref, initial):
    store.begin_round(episode, rid, prepared['observation'])
    remaining = ledger.remaining(run, episode, rid)['available']
    bound = bind_budget(config['phases'], remaining, config['measurement_refs'], config.get('bounds_kind','raw'))
    reservation_id = stable_id('reservation', [run, episode, rid])
    reserved = ledger.reserve(run, episode, rid, dict(bound['ledger_estimate'], reservation_id=reservation_id))
    if reserved['status'] != 'reserved':
        raise ValueError('WP06 reservation rejected: ' + str(reserved))
    refs = {}
    projections = {}
    for role in ('reference', 'new'):
        manifest, provenance = project_released_manifest(plan_ref['path'], plan_ref['sha256'], task, rid, role + '_manifest')
        refs[role] = manifest
        projections[role] = provenance
    directory = Path(root) / 'rounds' / task / ('%02d' % rid)
    diag = {}
    # Reserve two full-selection-equivalent prediction envelopes: each individual
    # call receives at most half the total WP06 evaluation reservation.
    cap = {k: (int(v / 4) if k.endswith('_bytes') else v / 4) for k,v in bound['evaluation_process_caps'].items()}
    for role in ('reference', 'new'):
        spec = {'task_id':task, 'source_root':config['source_root'], 'python_executable':config['python_executable'],
                'dataset_manifest':refs[role], 'checkpoint_path':prepared['parent']['path'],
                'checkpoint_sha256':prepared['parent']['sha256'], 'budget':cap}
        diag[role] = invoke_once(store, episode, rid, reservation_id, 'predict', 'diagnosis-'+role, spec, directory / ('diagnosis-'+role))
        if diag[role]['result'].get('status') != 'completed' or diag[role]['must_keep']:
            raise ValueError('diagnostic prediction failed; reservation retained for reconciliation')
    summary = summarize(task, refs['reference'], refs['new'],
        {'initial_checkpoint':initial['path'], 'initial_checkpoint_sha256':initial['sha256'],
         'parent_checkpoint_sha256':prepared['parent']['sha256'], 'prediction_phase':'pre_training'},
        {'reference':diag['reference']['result'], 'current':diag['new']['result']}, {'output_dir':str(directory / 'summary')})
    if summary['supervised_metrics'] is None or summary['reference_supervised_metrics'] is None:
        raise ValueError('released labels or matched predictions lack supervised metrics')
    history = _history(store, run, episode, rid)
    # File paths and full manifest contents are control-plane details; all
    # summary observations and provenance hashes remain visible to the planner.
    bounded = {k:v for k,v in summary.items() if k not in ('reference_manifest','current_manifest')}
    bounded['feature_stats'] = {k:v for k,v in bounded['feature_stats'].items() if k != 'path'}
    if config.get('wp07'):
        bounded.pop('summary_sha256',None)  # the original digest includes per-run output paths
        bounded['summary_semantic_sha256']=digest(bounded)
    bounded['manifests'] = {k:{'row_sha256':v['row_sha256'],'projected_manifest_sha256':v['projected_manifest_sha256']} for k,v in projections.items()}
    if config.get('wp07'):
        bounded['current_train_sha256']=prepared['train_manifest']['sha256']
        bounded['current_selection_sha256']=prepared['selection_manifest']['sha256']
    model_budget = ModelBudget(store, run, config['model_limits'])
    experiences=[]
    if config.get('wp07'):
        from trainer_harness.memory import select
        experiences=select(config['wp07']['snapshot'],task,'released-summary-v1',{'protocol':'L','stage':'post-first-round' if rid>1 else 'first-round','train_sha256':prepared['train_manifest']['sha256'],'selection_sha256':prepared['selection_manifest']['sha256'],'gate_sha256':config['wp07']['gate_sha256']})
    context={'task_id':task,'round_id':rid,'released_summary':bounded,
             'parent_checkpoint_sha256':prepared['parent']['sha256'],'budget_remaining':{'industrial_before_reservation':remaining,'industrial_after_reservation':ledger.remaining(run,episode,rid)['available'],'model':model_budget.remaining(episode,rid)},
             'recent_results':history,'experiences':experiences}
    store.append_event({'event_id':stable_id('wp06-context',[episode,rid]),'type':'wp06_context',
                        'episode_id':episode,'round_id':rid,'context':context,'original_summary_sha256':summary['summary_sha256'],'provenance':projections,
                        'diagnostic_attempts':{k:v['intent_event_id'] for k,v in diag.items()}})
    ticket = {}
    development = None
    if config.get('wp07'):
        from trainer_harness.integration.wp07_budget import DevelopmentLedger
        development=DevelopmentLedger(config['wp07']['ledger_path'],config['wp07']['comparison'])
    def reserve_model(preflight):
        if (preflight['request_id'] != task+'-'+str(rid) or preflight['base_url'] != config['model_config']['base_url']
                or preflight['max_output_tokens'] != 1024
                or preflight['total_token_reservation'] != preflight['prompt_tokens']+1024):
            raise ValueError('model preflight identity mismatch')
        # Four individually timed network operations plus bounded bookkeeping.
        wall_bound = preflight['timeout_seconds'] * 4 + 60
        if development:
            ticket['development_id']='model:'+run+':'+task+':'+str(rid)
            development.reserve(ticket['development_id'],'model',{'calls':1,'input_tokens':preflight['prompt_tokens'],'output_tokens':1024,'tokens':preflight['total_token_reservation'],'model_wall_seconds':wall_bound},preflight)
        reservation = model_budget.reserve(episode,rid,preflight['prompt_tokens'],1024,wall_bound,preflight)
        ticket['id'] = reservation
        return {'status':'reserved','reservation_id':reservation, **{k:preflight[k] for k in ('request_id','prompt_sha256','context_sha256')}}
    try:
        result=plan(context, config['model_config'], Path(root)/'model', task+'-'+str(rid), before_generate=reserve_model, policy_bundle=config['wp07']['bundle'] if config.get('wp07') else None)
    except ContextCapacityBlocked as exc:
        store.append_event({'event_id':stable_id('wp06-model',[episode,rid]),'type':'wp06_model_call',
            'episode_id':episode,'round_id':rid,'status':'context_capacity_blocked','trace_path':exc.evidence_path,
            'usage':exc.trace.get('usage'),'wall_seconds':exc.trace.get('elapsed_seconds'),
            'model_service_cost':{'value':None,'reason':'not metered by cloud service'}})
        raise
    except Exception:
        if ticket.get('id'):
            model_budget.settle(ticket['id'],None,None,False)
        raise
    trace=result['trace']
    model_status = model_budget.settle(ticket['id'],trace.get('usage'),trace.get('elapsed_seconds'),trace.get('generation_started')) if ticket.get('id') else None
    if development and ticket.get('development_id'):
        u=trace.get('usage') or {}; actual={'calls':1,'model_wall_seconds':trace['elapsed_seconds']}
        for src,dst in (('prompt_tokens','input_tokens'),('completion_tokens','output_tokens')):
            if type(u.get(src)) is int:actual[dst]=u[src]
        if 'input_tokens' in actual and 'output_tokens' in actual:actual['tokens']=actual['input_tokens']+actual['output_tokens']
        unknown={k:{'reason':'service usage unavailable'} for k in ('input_tokens','output_tokens','tokens') if k not in actual}
        development.settle(ticket['development_id'],actual,unknown); development.close()
    store.append_event({'event_id':stable_id('wp06-model',[episode,rid]),'type':'wp06_model_call',
        'episode_id':episode,'round_id':rid,'status':result['status'],'action':result['action'],
        'trace_path':result['evidence_path'],'usage':trace.get('usage'),
        'wall_seconds':trace.get('elapsed_seconds'),'reservation_id':ticket.get('id'),'model_budget_status':model_status,
        'model_service_cost':{'value':None,'reason':'not metered by cloud service'}})
    if ticket.get('id') and model_status != 'settled':
        raise ValueError('model usage unknown or exceeded; next round blocked')
    if not ticket.get('id'):
        raise ValueError('model preflight or budget admission failed; generation not admitted')
    return result, diag, bound
