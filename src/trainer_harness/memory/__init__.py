"""Immutable, evidence-bound M1 fact snapshot; no runtime updates."""
import hashlib, json, sqlite3
from pathlib import Path
from trainer_harness.policy import seal, verify

def _filehash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_snapshot():
    closure=json.loads(Path('reports/inner/replay/closure.json').read_text(encoding='utf-8'))
    dbref=closure['references']['artifacts/inner-join/main/run.sqlite']
    check=Path('management/integration-delivery/loop-independent-acceptance.json')
    if _filehash(dbref['path']) != dbref['sha256'] or _filehash(check)!='eda4191de551bcb2585c1d590f753ea96a97c6c3f0b5f6e7f3bc3012831544b6': raise ValueError('source hash mismatch')
    report=json.loads(check.read_text(encoding='utf-8'))
    if report['status']!='pass': raise ValueError('source not independently accepted')
    db=sqlite3.connect(Path(dbref['path']).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        episodes=dict(db.execute('select task_id,episode_id from episodes'))
        if set(episodes)!={'A','B','C'}: raise ValueError('missing M1 episode')
        for episode in episodes.values():
            rounds=db.execute('select round_id,state from rounds where episode_id=? order by round_id',(episode,)).fetchall()
            if [r[0] for r in rounds]!=list(range(1,11)) or any(r[1]!='submitted' for r in rounds): raise ValueError('incomplete M1 episode')
        def decision(n):
            raw,sha=db.execute('select decision_json,decision_sha256 from decisions where episode_id=? and round_id=?',(episodes['A'],n)).fetchone()
            return {'round':n,'decision':json.loads(raw),'decision_sha256':sha}
        first,second=decision(1),decision(2)
        def event(n, kind):
            matches=[]
            for raw,sha in db.execute('select event_json,event_sha256 from events'):
                obj=json.loads(raw)
                if obj.get('identity')==[episodes['A'],n] and obj.get('type')==kind: matches.append({'id':obj['event_id'],'sha256':sha,'payload':obj['payload']})
            if len(matches)!=1: raise ValueError('missing or ambiguous event')
            return matches[0]
        planned=event(2,'round_planned'); evaluated=event(2,'round_evaluated')
        prep=planned['payload']['prepared']; result=evaluated['payload']; spec=planned['payload']['train_spec']
        if first['decision']['decision']!='adopt_candidate' or second['decision']['primary_reason']!='primary_gain_too_small': raise ValueError('M1 fact changed')
        ref={'path':dbref['path'],'sha256':dbref['sha256'],'episode_id':episodes['A'],'task':'A'}
        entry={'experience_id':'m1-a-gate-02','version':1,'status':'validated','applicable_tasks':['A'],'schema':'released-summary-v1','preconditions':{'protocol':'L','stage':'post-first-round','train_sha256':prep['train_manifest']['sha256'],'selection_sha256':prep['selection_manifest']['sha256'],'gate_sha256':second['decision']['gate_config_sha256']},'hypothesis':'An individual continuation may fail the fixed gain threshold; this is an observed case, not a predictive rule.', 'experiment_ids':{'candidate_id':spec['candidate_id'],'attempt_id':spec['attempt_id']},'action':prep['recommendation'],'observed_outcomes':{'decision':second,'parent_macro_f1':result['parent']['metrics']['macro_f1'],'candidate_macro_f1':result['candidate']['metrics']['macro_f1'],'parent_prediction_sha256':result['parent']['prediction_sha256'],'candidate_prediction_sha256':result['candidate']['prediction_sha256']},'source_events':[{'event_id':x['id'],'sha256':x['sha256']} for x in (planned,evaluated)],'counterexamples':[first],'excluded_conditions':['other task','other data/selection or changed gate','future rounds cannot be predicted from this case'],'resource_range':'see original run reservations; no extrapolation','evidence_refs':[ref], 'created_after_episode':'M1-complete-2026-11-12','supersedes':None}
        return seal({'snapshot_id':'wp07-m1-v1','version':1,'created_after_episode':'M1-complete-2026-11-12','source_complete_episode_refs':{'run_sqlite':dbref,'episodes':episodes,'independent_acceptance_sha256':_filehash(check)},'validated_entries':[entry],'tentative_refs':[{'source':'WP06 two-round prefixes','status':'tentative','use':'not validated'}]})
    finally: db.close()
def select(snapshot, task_id, schema, conditions):
    verify(snapshot)
    if not isinstance(conditions,dict): raise ValueError('invalid conditions')
    return [x for x in snapshot['validated_entries'] if x['status']=='validated' and task_id in x['applicable_tasks'] and x['schema']==schema and all(conditions.get(k)==v for k,v in x['preconditions'].items())][:3]
