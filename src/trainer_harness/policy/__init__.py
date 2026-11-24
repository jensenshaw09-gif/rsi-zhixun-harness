import copy, hashlib, json, math
from decimal import Decimal

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seal(value):
    out=copy.deepcopy(value); out.pop('sha256',None); out['sha256']=digest(out); return out
def verify(value):
    if not isinstance(value,dict) or value.get('sha256') != digest({k:v for k,v in value.items() if k!='sha256'}): raise ValueError('hash mismatch')
    return value
def make_base_bundle():
    return seal({'schema_version':1,'policy_id':'wp07-base','version':1,'base_sha256':None,'task_guidance':'Consider observed evidence, budget and potential downside before choosing an experiment.','diagnostic_rules':'fixed-host-gate','experience_selector':'validated-exact-v1','action_preferences':'strict-action-v1','created_after_episode':'M1-complete'})
def validate_bundle(b):
    verify(b)
    keys={'schema_version','policy_id','version','base_sha256','task_guidance','diagnostic_rules','experience_selector','action_preferences','created_after_episode','sha256'}
    if set(b)!=keys or b['schema_version']!=1 or not isinstance(b['task_guidance'],str) or not 1<=len(b['task_guidance'])<=1200 or (b['diagnostic_rules'],b['experience_selector'],b['action_preferences'])!=('fixed-host-gate','validated-exact-v1','strict-action-v1'): raise ValueError('invalid bundle')
    return b
def validate_proposal(p):
    keys={'one_change','preconditions','hypothesis','expected_evidence','counterexample','source_refs'}
    if not isinstance(p,dict) or set(p)!=keys or not isinstance(p['one_change'],dict) or set(p['one_change'])!={'field','value'} or p['one_change']['field']!='task_guidance': raise ValueError('invalid patch schema')
    fields=[p['one_change']['value'],p['preconditions'],p['hypothesis'],p['expected_evidence'],p['counterexample']]
    if any(not isinstance(x,str) or not x.strip() or len(x)>1200 for x in fields) or not isinstance(p['source_refs'],list) or not 1<=len(p['source_refs'])<=3 or any(not isinstance(x,str) or not x.strip() or len(x)>400 for x in p['source_refs']): raise ValueError('invalid proposal content')
    return p
def apply_patch(bundle, proposal):
    validate_bundle(bundle); validate_proposal(proposal)
    old=bundle['task_guidance']; new=proposal['one_change']['value']
    if old==new: raise ValueError('patch does not change guidance')
    result=copy.deepcopy(bundle); result.update(policy_id='wp07-candidate',version=bundle['version']+1,base_sha256=bundle['sha256'],task_guidance=new)
    return seal(result), {'field':'task_guidance','old_value_sha256':digest(old),'new_value_sha256':digest(new),'proposal_sha256':digest(proposal)}
def promotion(base, candidate, compatibility, evidence_refs):
    if compatibility is not True: return {'decision':'reject','primary_reason':'compatibility_failed','evidence_refs':evidence_refs}
    names=('A','B','C','rejected_training_count','industrial_cpu')
    if any(type(x.get(k)) not in (int,float) or not math.isfinite(x[k]) for x in (base,candidate) for k in names) or any(not 0<=x['A']<=1 or x['B']<0 or x['C']<0 or x['industrial_cpu']<0 or type(x['rejected_training_count']) is not int or x['rejected_training_count']<0 for x in (base,candidate)) or base['B']<=0 or base['C']<=0 or base['industrial_cpu']<=0: return {'decision':'reject','primary_reason':'unknown_or_invalid_metrics','evidence_refs':evidence_refs}
    da=candidate['A']-base['A']; db=candidate['B']/base['B']-1; dc=candidate['C']/base['C']-1
    D=lambda x: Decimal(str(x))
    a_delta=D(candidate['A'])-D(base['A'])
    protected=(a_delta >= Decimal('-0.002') and D(candidate['B']) <= D(base['B'])*Decimal('1.01') and D(candidate['C']) <= D(base['C'])*Decimal('1.01'))
    positive=(a_delta >= Decimal('0.002') or D(candidate['B']) <= D(base['B'])*Decimal('0.98') or D(candidate['C']) <= D(base['C'])*Decimal('0.98') or (base['rejected_training_count']-candidate['rejected_training_count']>=1 and D(candidate['industrial_cpu'])<=D(base['industrial_cpu'])*Decimal('0.9')))
    return {'decision':'promote_development_candidate' if protected and positive else 'reject','primary_reason':'threshold_met' if protected and positive else ('protection_failed' if not protected else 'no_minimum_gain'),'deltas':{'A':da,'B_relative':db,'C_relative':dc,'industrial_cpu_relative':candidate['industrial_cpu']/base['industrial_cpu']-1},'evidence_refs':evidence_refs,'production_validated':False}
