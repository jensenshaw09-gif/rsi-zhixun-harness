"""Bounded WP07 single proposal, paired probes and frozen development replay."""
from __future__ import annotations
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
from trainer_harness.runtime._common import digest
from trainer_harness.runtime.manifest import build_run_manifest
from trainer_harness.integration.wp07_budget import DevelopmentLedger
from trainer_harness.policy import make_base_bundle,apply_patch,promotion
from trainer_harness.memory import load_snapshot
from trainer_harness.planner import propose_patch,ContextCapacityBlocked

ROOT=Path('artifacts/wp07/engineering-v1').resolve()
def write(name,obj):
 path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise ValueError('immutable output already exists: '+str(path))
 path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8');return str(path)

def propose(comparison,snapshot,base,dev,index):
 prior=json.loads(Path('reports/wp06/integration/cloud-v2-evidence.json').read_text(encoding='utf8'))
 examples=[]
 for t in ('A','C'):
  r=next(r for r in prior['rounds'] if r['task']==t and r['round_id']==1)
  examples.append({'source_ref':'wp06:'+t+'1','task':t,'action':r['action'],'parent_metrics':r['evaluation']['parent']['metrics'],'candidate_metrics':r['evaluation']['candidate']['metrics'],'gate':r['evaluation']['gate'],'industrial_cost':r['industrial_budget']['actual'],'model_cost':r['model_budget']['actual']})
 context={'task_id':'A','round_id':2,'parent_checkpoint_sha256':next(x for x in prior['rounds'] if x['task']=='A' and x['round_id']==1)['parent_checkpoint_sha256'],
          'released_summary':{'failure_signature':'A1 and C1 candidate worsened fixed primary metric and was rejected; this is evidence of individual cases, not universal rule','legal_evidence':examples,'allowed_source_refs':['wp06:A1','wp06:C1'],'base_bundle':base,'frozen_snapshot':snapshot},
          'budget_remaining':dev.remaining(),'recent_results':examples,'experiences':[]}
 ticket={}
 def before(x):
  identity='proposal:'+str(index); cap=x['timeout_seconds']*4+60
  dev.reserve(identity,'model',{'calls':1,'input_tokens':x['prompt_tokens'],'output_tokens':x['max_output_tokens'],'tokens':x['total_token_reservation'],'model_wall_seconds':cap},x);ticket['id']=identity
  return {'status':'reserved','reservation_id':identity,**{k:x[k] for k in ('request_id','prompt_sha256','context_sha256')}}
 model={'base_url':'http://127.0.0.1:18081/v1','context_limit':172032,'timeout_seconds':300,'margin_tokens':128}
 try:result=propose_patch(context,model,ROOT/'proposal','proposal-'+str(index),before_generate=before)
 except ContextCapacityBlocked:raise
 except Exception:
  if ticket:dev.settle(ticket['id'],{'calls':1},{'input_tokens':{'reason':'unknown'},'output_tokens':{'reason':'unknown'},'tokens':{'reason':'unknown'},'model_wall_seconds':{'reason':'unknown'}})
  raise
 trace=result['trace'];u=trace.get('usage') or {};actual={'calls':1,'model_wall_seconds':trace['elapsed_seconds']}
 for src,dst in (('prompt_tokens','input_tokens'),('completion_tokens','output_tokens')):
  if type(u.get(src)) is int:actual[dst]=u[src]
 if 'input_tokens' in actual and 'output_tokens' in actual:actual['tokens']=actual['input_tokens']+actual['output_tokens']
 unknown={k:{'reason':'service usage unavailable'} for k in ('input_tokens','output_tokens','tokens') if k not in actual}
 if not ticket:raise ValueError('proposal generation not budget-admitted')
 if dev.settle(ticket['id'],actual,unknown)!='settled':raise ValueError('proposal cost unknown or exceeded')
 write('proposal-'+str(index)+'-result.json',{'status':result['status'],'action':result['action'],'trace_path':result['evidence_path'],'usage':u,'actual':actual})
 if result['status']!='ok' or result['action'].get('kind')=='keep':return None
 if not set(result['action']['source_refs']).issubset({'wp06:A1','wp06:C1'}):return None
 try:candidate,diff=apply_patch(base,result['action'])
 except ValueError:return None
 write('candidate-bundle.json',candidate);write('candidate-diff.json',diff)
 return candidate

def _frozen_sources():
 paths=['src/trainer_harness/integration/wp07_cycle.py','src/trainer_harness/integration/wp07_budget.py','src/trainer_harness/integration/wp06_planning.py','src/trainer_harness/integration/replay.py','src/trainer_harness/integration/rounds.py','src/trainer_harness/planner/adapter.py','src/trainer_harness/policy/__init__.py','src/trainer_harness/memory/__init__.py','src/trainer_harness/tracking/offline.py','src/trainer_harness/tracking/_swan_worker.py']
 return {'files':{x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in paths},'combined_sha256':hashlib.sha256(b''.join(Path(x).read_bytes() for x in paths)).hexdigest()}

def _make_run(comparison,snapshot,bundle,label,tasks,count,sources):
 c=json.loads(Path('configs/wp06/cloud-20261113-v2.json').read_text(encoding='utf8'))
 c['policy']='wp07-experiment-v1';c['tasks']=tasks;c['rounds']=count;c['output_dir']=str(ROOT/label)
 for t in 'ABC':c['task_budgets'][t]['phases']=comparison['budgets']['industrial']['phase_envelopes'][t]
 c['wp07']={'ledger_path':str(ROOT/'development.sqlite'),'comparison':comparison,'snapshot':snapshot,'bundle':bundle,'gate_sha256':digest(c['gate_config'])}
 m=c['run_manifest'];m.pop('manifest_sha256');m['run_id']='wp07-'+label+'-v1';m['runtime']['started_at']=datetime.now(timezone.utc).isoformat();ref={'version':'wp07-engineering-v1','sha256':sources['combined_sha256']}
 m['environment']['code']=ref;m['versions']['harness']=ref;m['versions']['trainer']=ref;m['policy']['tools']=ref
 m['policy']['policy_bundle']={'version':bundle['policy_id']+'-'+str(bundle['version']),'sha256':bundle['sha256']}
 m['experience']['snapshot']={'version':snapshot['snapshot_id'],'sha256':snapshot['sha256']};m['versions']['experience']=m['experience']['snapshot'];m['experience']['max_entries']=3;m['experience']['allowed_versions']='frozen M1 verified snapshot only';m['experience']['retrieval_config']='exact task schema release stage train selection gate hashes'
 c['run_manifest']=build_run_manifest(m)
 write('run-configs/'+label+'.json',c)
 return c

def _run_rows(root):
 import sqlite3
 db=sqlite3.connect(Path(root)/'run.sqlite');db.row_factory=sqlite3.Row
 eps={r['episode_id']:r['task_id'] for r in db.execute('select episode_id,task_id from episodes')};events=[json.loads(r[0]) for r in db.execute('select event_json from events order by rowid')];rows=[]
 for ep,task in eps.items():
  for row in db.execute('select round_id,state from rounds where episode_id=? order by round_id',(ep,)):
   rid=row['round_id'];ev=next((e for e in events if e.get('event_id')==__import__('trainer_harness.runtime._common',fromlist=['stable_id']).stable_id('evt',['round_evaluated',[ep,rid]])),None)
   model=next((e for e in events if e.get('type')=='wp06_model_call' and e.get('episode_id')==ep and e.get('round_id')==rid),None)
   ctx=next((e for e in events if e.get('type')=='wp06_context' and e.get('episode_id')==ep and e.get('round_id')==rid),None)
   plan=next((e for e in events if e.get('event_id')==__import__('trainer_harness.runtime._common',fromlist=['stable_id']).stable_id('evt',['round_planned',[ep,rid]])),None)
   cost=db.execute('select status,actual_json,unknown_json from reservations where episode_id=? and round_id=?',(ep,rid)).fetchone()
   rows.append({'task':task,'round':rid,'state':row['state'],'evaluation':ev['payload'] if ev else None,'model':model,'context':ctx['context'] if ctx else None,'train_spec':plan['payload'].get('train_spec') if plan else None,'industrial_cost':json.loads(cost['actual_json']) if cost and cost['actual_json'] else None,'cost_status':cost['status'] if cost else None,'cost_unknown':json.loads(cost['unknown_json']) if cost and cost['unknown_json'] else None})
 db.close();return rows

def _metrics(rows):
 if len(rows)!=6 or any(r['state']!='submitted' or not r['evaluation'] or r['cost_status']!='settled' or r['cost_unknown'] or not r['industrial_cost'] for r in rows):raise ValueError('incomplete six-round evaluation')
 result={}
 for task in 'ABC':
  rr=[r for r in rows if r['task']==task]
  if len(rr)!=2:raise ValueError('wrong window')
  vals=[]
  for r in rr:
   e=r['evaluation'];selected=e['candidate'] if e['gate']['decision']=='adopt_candidate' else e['parent'];key='macro_f1' if task=='A' else 'rmse'
   if selected.get('status')!='ok':raise ValueError('missing selected metric')
   vals.append(selected['metrics'][key])
  result[task]=sum(vals)/2
 result['rejected_training_count']=sum(r['evaluation']['gate']['decision']=='keep_current' and r['train_spec'] is not None for r in rows)
 result['industrial_cpu']=sum(r['industrial_cost']['amounts']['cpu_seconds'] for r in rows)
 return result

def run_cycle(config_path):
 comparison=json.loads(Path(config_path).read_text(encoding='utf8'))
 if comparison['id']!='wp07-engineering-comparison-v1':raise ValueError('unexpected comparison config')
 ROOT.mkdir(parents=True,exist_ok=False)
 snapshot=load_snapshot();base=make_base_bundle()
 if snapshot['sha256']!=comparison['design']['snapshot_sha256'] or base['sha256']!=comparison['design']['base_bundle_sha256']:raise ValueError('frozen snapshot or base differs')
 sources=_frozen_sources();write('frozen-sources.json',sources);write('comparison.json',comparison);write('snapshot.json',snapshot);write('base-bundle.json',base)
 dev=DevelopmentLedger(ROOT/'development.sqlite',comparison)
 try:
  candidate=None
  for index in range(1,comparison['budgets']['search']['max_proposals']+1):
   candidate=propose(comparison,snapshot,base,dev,index)
   if candidate is not None:break
  if candidate is None:raise ValueError('no valid proposal within frozen maximum; none fabricated')
  from trainer_harness.integration.replay import run_replay
  probe=[]
  for label,bundle in (('probe-base',base),('probe-patched',candidate)):
   cfg=_make_run(comparison,snapshot,bundle,label,['A'],1,sources);run_replay(cfg);probe.append(_run_rows(cfg['output_dir']))
  left,right=probe[0][0],probe[1][0]
  fields=('parent_checkpoint_sha256','train_manifest','selection_manifest')
  if any(not r['evaluation'] or not r['evaluation'].get('parent') or r['evaluation']['parent'].get('status')!='ok' for r in (left,right)):
   raise ValueError('paired probe lacks actual parent selection metrics')
  if left['train_spec'] and right['train_spec'] and any(left['train_spec'][k]!=right['train_spec'][k] for k in fields):raise ValueError('same-parent probe input mismatch')
  for k in ('task_id','round_id','parent_checkpoint_sha256','released_summary','experiences'):
   if left['context'][k]!=right['context'][k]:raise ValueError('paired probe context differs: '+k)
  write('probe-comparison.json',{'status':'paired_real_probe','base':left,'patched':right,'protected_fields_equal':list(fields),'same_snapshot_sha256':snapshot['sha256'],'only_policy_diff':'task_guidance','training_arms':sum(r['train_spec'] is not None for r in (left,right)),'caveat':'one-step probe; keep has real parent selection evaluation, not fabricated training'})
  cfg=_make_run(comparison,snapshot,candidate,'candidate-window',['A','B','C'],2,sources);run_replay(cfg)
  rows=_run_rows(cfg['output_dir']);candidate_metrics=_metrics(rows)
  prior=json.loads(Path('reports/wp06/integration/cloud-v2-evidence.json').read_text(encoding='utf8'))
  old=[{'task':r['task'],'round':r['round_id'],'state':r['state'],'evaluation':r['evaluation'],'train_spec':r['train_spec'],'industrial_cost':r['industrial_budget']['actual'],'cost_status':r['industrial_budget']['status'],'cost_unknown':r['industrial_budget']['unknown']} for r in prior['rounds']]
  base_metrics=_metrics(old)
  integrity = (len(rows)==6 and all(r['state']=='submitted' and r['cost_status']=='settled' and not r['cost_unknown'] for r in rows)
               and all(r['evaluation'] and r['evaluation']['parent'] and r['evaluation']['parent'].get('status')=='ok' for r in (left,right)))
  decision=promotion(base_metrics,candidate_metrics,integrity,{'candidate_run':cfg['output_dir'],'reference':'reports/wp06/integration/cloud-v2-evidence.json','probe':str(ROOT/'probe-comparison.json')})
  write('promotion.json',{'decision':decision,'reference':base_metrics,'candidate':candidate_metrics,'purpose':'numerical engineering development gate only; unequal historical budgets; not scientific matched effect','full_m3_complete':False,'status':'pending_independent_compatibility','active_bundle':None,'activation':'requires separately hash-bound independent review and policy-finalize'})
  write('candidate-window-rows.json',rows)
  state=dev.remaining();write('development-remaining.json',state)
  return {'status':'completed','output_dir':str(ROOT),'promotion':decision}
 finally:dev.close()

if __name__=='__main__':
 try:print(json.dumps(run_cycle(sys.argv[1]),ensure_ascii=False,sort_keys=True))
 except Exception as exc:
  print(json.dumps({'status':'error','type':type(exc).__name__,'message':str(exc)},ensure_ascii=False),file=sys.stderr);raise
