"""WP08 provisional Linux fixture. Only public manifests; never an official SDK."""
import hashlib,json,os,shutil,sqlite3,subprocess,sys,time,datetime
from pathlib import Path
from trainer_harness.platform import LocalFileAdapter,CONTRACT,digest,submission_id
from trainer_harness.runtime.store import RunStore
from trainer_harness.runtime.manifest import build_run_manifest
from trainer_harness.runtime.artifacts import publish,validate,canonical as artifact_canonical
from trainer_harness.integration.wp07_budget import DevelopmentLedger
from trainer_harness.integration.budget_binding import bind_budget
from trainer_harness.integration.attempts import LifecycleBuffer
from trainer_harness.executor import api as executor
from trainer_harness.evaluation.api import evaluate,gate
from trainer_harness.evaluation.summary import summarize
from trainer_harness.planner import plan,ContextCapacityBlocked
from trainer_harness.policy import make_base_bundle
from trainer_harness.tracking.offline import OfflineTracker

INPUT=Path('/inputs');OUT=Path('/output');CONFIG=Path('/config/linux-development-v3.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 return path
def cg():
 root=Path('/sys/fs/cgroup');out={}
 for name in ('cpu.max','cpu.stat','memory.current','memory.max','memory.peak','memory.events','pids.current','io.stat'):
  p=root/name;out[name]=p.read_text().strip() if p.exists() else None
 return out
def cpu(c):return int(dict(x.split() for x in c['cpu.stat'].splitlines())['usage_usec'])/1000000
def disk(root):return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
def envelope_manifest(m):
 keys=('path','sha256','bytes','rows','purpose','released_round','allowed_train','allowed_selection','allowed_final')
 x={k:m[k] for k in keys};x['path']=str(Path(x['path']).relative_to(INPUT));x['label_status']='released';return x
def env_for(task,profile,run_id='wp08-linux-v1'):
 ms=profile['manifests'];return {'contract_version':CONTRACT,'run_id':run_id,'episode_id':'episode-'+task,'task_id':task,'round_id':1,'batch_id':'batch-'+task+'-1','protocol':'L','parent_checkpoint_sha256':profile['initial_sha256'],'train_manifest':envelope_manifest(ms['train']['manifest']),'selection_manifest':envelope_manifest(ms['selection']['manifest'])}
def decision_identity(env):
 return {key:env[key] for key in ('contract_version','run_id','episode_id','task_id','round_id','batch_id','parent_checkpoint_sha256')}

def network_check():
 import socket
 result={'uid':os.getuid(),'cgroup':cg(),'network':'none','default_route':Path('/proc/net/route').read_text()}
 try:socket.create_connection(('1.1.1.1',443),timeout=2);result['external_connect']='unexpected_success'
 except OSError as e:result['external_connect']='blocked: '+type(e).__name__
 for name,path in [('root','/root-write-test'),('input','/inputs/write-test'),('config','/config/write-test')]:
  try:Path(path).write_text('x');result[name+'_write']='unexpected_success'
  except OSError as e:result[name+'_write']='blocked: '+type(e).__name__
 profiles=json.loads((INPUT/'profiles.json').read_text(encoding='utf8'))['profiles'];env=env_for('A',profiles['A']);adapter=LocalFileAdapter('/inputs','/output','/output/network-platform',[env],{'protocol':'L','labels_released_before_training':True});adapter.next_batch()
 try:adapter.next_batch();result['ack_before_next']='unexpected_success'
 except ValueError:result['ack_before_next']='blocked'
 adapter.close()
 f=OUT/'fsync-probe';f.write_text('wp08',encoding='utf8');fd=os.open(OUT,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 conn=sqlite3.connect(OUT/'fsync-probe.sqlite');conn.execute('pragma journal_mode=delete');conn.execute('pragma synchronous=extra');conn.execute('create table x(v)');conn.execute('insert into x values (1)');conn.commit();result['sqlite_integrity']=conn.execute('pragma integrity_check').fetchone()[0];result['sqlite_synchronous']=conn.execute('pragma synchronous').fetchone()[0];conn.close();write(OUT/'network-check.json',result);print(json.dumps(result));return

def record_attempt(store,task,op,operation,spec,out):
 identity='wp08-'+task+'-'+op;store.append_event({'event_id':identity+'-intent','type':'wp08_attempt_intent','task_id':task,'operation':operation,'operation_id':op,'spec':spec,'output_dir':str(out)})
 buf=LifecycleBuffer();result=getattr(executor,operation)(spec,str(out),event_callback=buf)
 for i,event in enumerate(buf.events):store.append_event({'event_id':identity+'-lifecycle-'+str(i),'type':'integration_executor_lifecycle','episode_id':'episode-'+task,'operation_id':op,'sequence':i,'payload':event})
 store.append_event({'event_id':identity+'-result','type':'integration_attempt_result','episode_id':'episode-'+task,'round_id':1,'operation_id':op,'result':result,'lifecycle_dropped':buf.dropped})
 if buf.dropped or result.get('status')!='completed':raise ValueError('actual '+op+' failed: '+str(result.get('error')))
 return result

def publish_checkpoint(task, checkpoint, train=None, tag='selected'):
 root=OUT/'published';root.mkdir(parents=True,exist_ok=True);expected_checkpoint_sha256=sha(checkpoint)
 if train is not None:
  source=Path(train['checkpoint_path']).parent
  files=[{'path':Path(v['path']).name,'sha256':v['sha256'],'bytes':v['bytes']} for v in train['artifact_manifest']['files']]
 else:
  source=OUT/'runs'/task/('staging-'+tag);source.mkdir(parents=True,exist_ok=False)
  shutil.copyfile(checkpoint,source/'checkpoint.npz');q=source/'checkpoint.npz';files=[{'path':q.name,'sha256':sha(q),'bytes':q.stat().st_size}]
 manifest={'schema_version':1,'files':files};name=hashlib.sha256(artifact_canonical(manifest)).hexdigest();target=root/name
 if target.exists():
  validate(str(target),manifest)
 else:
  info=publish(str(source),str(root),manifest)
  if not info['all_directory_fsync_supported']:raise ValueError('directory fsync unavailable')
 checkpoint_out=target/Path(checkpoint).name
 if sha(checkpoint_out)!=expected_checkpoint_sha256:raise ValueError('published checkpoint differs')
 return checkpoint_out

def durable_send(store, adapter, decision):
 identity=decision['submission_id'];payload=digest(decision)
 with store.transaction():
  old=store.connection.execute('SELECT payload_sha256 FROM wp08_outbox WHERE submission_id=?',(identity,)).fetchone()
  if old:raise ValueError('existing outbox requires query/reconciliation; no repeat send')
  store.connection.execute('INSERT INTO wp08_outbox VALUES (?,?,?,?,?)',(identity,payload,json.dumps(decision,sort_keys=True,separators=(',',':')), 'send_intent',None))
  store.append_event({'event_id':'wp08-outbox-'+identity,'type':'wp08_outbox_send_intent','submission_id':identity,'payload_sha256':payload})
 return adapter.submit(decision)

def durable_ack(store, identity, receipt):
 with store.transaction():
  row=store.connection.execute('SELECT status FROM wp08_outbox WHERE submission_id=?',(identity,)).fetchone()
  if not row or row[0]!='send_intent' or receipt.get('submission_id')!=identity or receipt.get('status')!='accepted':raise ValueError('receipt identity/status mismatch')
  store.connection.execute('UPDATE wp08_outbox SET status=?,receipt_json=? WHERE submission_id=?',('acknowledged',json.dumps(receipt,sort_keys=True,separators=(',',':')),identity))
  store.append_event({'event_id':'wp08-ack-'+identity,'type':'wp08_outbox_ack','submission_id':identity,'receipt':receipt})

def selected_resource(task,profile,store,tracker,dev,cfg,run_id,rule_mode=False):
 start=cg();startdisk=disk(OUT);starttime=time.monotonic();budget=cfg['task_budgets'][task]
 remain=dev.remaining();per=budget['phases'];raw={d:sum(per[k][d] for k in per)*1.2 for d in ('cpu_seconds','disk_bytes','wall_seconds','memory_bytes')}
 reservation_id='industrial:'+task+(':regression' if rule_mode else '')
 dev.reserve(reservation_id,'industrial',{'cpu_seconds':raw['cpu_seconds'],'disk_bytes':raw['disk_bytes'],'peak_memory_bytes':8000000000},{'task':task,'wall_bound_seconds':raw['wall_seconds']+1260,'cgroup_start':start})
 remaining={'wall_seconds':remain['development_wall_seconds'],'cpu_seconds':remain['cpu_seconds'],'disk_bytes':remain['disk_bytes'],'memory_bytes':remain['peak_memory_bytes']}
 bound=bind_budget(per,remaining,budget['measurement_refs'],budget.get('bounds_kind','raw'));prediction_budget=bound['evaluation_process_caps'];man={k:v['manifest'] for k,v in profile['manifests'].items()};parent=profile['initial_checkpoint'];parenthash=profile['initial_sha256']
 if sha(parent)!=parenthash:raise ValueError('initial hash mismatch')
 env=env_for(task,profile,run_id);adapter=LocalFileAdapter('/inputs','/output','/output/platform/'+task,[env],{'protocol':'L','labels_released_before_training':True});current=adapter.next_batch()
 if current!=env:raise ValueError('batch differs')
 try:adapter.next_batch();raise ValueError('ACK boundary failed')
 except ValueError as ex:
  if str(ex)=='ACK boundary failed':raise
 pred_base={'task_id':task,'source_root':'/inputs/packs','python_executable':sys.executable,'checkpoint_path':parent,'checkpoint_sha256':parenthash,'budget':prediction_budget}
 if task=='A' and not rule_mode:
  pred={}
  for role in ('reference','new'):
   pred[role]=record_attempt(store,task,'diagnosis-'+role,'predict',dict(pred_base,dataset_manifest=man[role]),OUT/'runs'/task/('diagnosis-'+role))
  summ=summarize(task,man['reference'],man['new'],{'initial_checkpoint':parent,'initial_checkpoint_sha256':parenthash,'parent_checkpoint_sha256':parenthash,'prediction_phase':'pre_training'},{'reference':pred['reference'],'current':pred['new']},{'output_dir':str(OUT/'runs'/task/'summary')})
  view={k:v for k,v in summ.items() if k not in ('reference_manifest','current_manifest')};view['feature_stats']={k:v for k,v in view['feature_stats'].items() if k!='path'}
  context={'task_id':task,'round_id':1,'released_summary':view,'parent_checkpoint_sha256':parenthash,'budget_remaining':dev.remaining(),'recent_results':[],'experiences':[]};ticket={}
  def before(p):
   ident='model:A1';wall=p['timeout_seconds']*4+60;dev.reserve(ident,'model',{'calls':1,'input_tokens':p['prompt_tokens'],'output_tokens':p['max_output_tokens'],'tokens':p['total_token_reservation'],'model_wall_seconds':wall},p);ticket['id']=ident
   return {'status':'reserved','reservation_id':ident,**{k:p[k] for k in ('request_id','prompt_sha256','context_sha256')}}
  result=plan(context,cfg['model_config'],OUT/'model','A-1',before_generate=before,policy_bundle=make_base_bundle());trace=result['trace'];u=trace.get('usage') or {};actual={'calls':1,'model_wall_seconds':trace['elapsed_seconds']}
  for src,dst in (('prompt_tokens','input_tokens'),('completion_tokens','output_tokens')):
   if type(u.get(src)) is int:actual[dst]=u[src]
  if 'input_tokens' in actual and 'output_tokens' in actual:actual['tokens']=actual['input_tokens']+actual['output_tokens']
  unknown={k:{'reason':'unavailable'} for k in ('input_tokens','output_tokens','tokens') if k not in actual}
  if not ticket or dev.settle(ticket['id'],actual,unknown)!='settled':raise ValueError('cloud model cost not settled')
  action=result['action'];write(OUT/'runs'/task/'model-action.json',{'status':result['status'],'action':action,'trace':result['evidence_path']})
  if action['kind']=='keep':
   kp=record_attempt(store,task,'cloud-keep-selection','predict',dict(pred_base,dataset_manifest=man['selection']),OUT/'runs'/task/'cloud-keep-prediction')
   km=evaluate(task,man['selection'],kp);write(OUT/'runs'/task/'cloud-keep-evaluation.json',km)
   keep_checkpoint=publish_checkpoint(task,parent,tag='cloud-keep')
   kr=write(OUT/'runs'/task/'cloud-keep-resource.json',{'cgroup':cg(),'status':'preliminary before keep ACK; final aggregate recorded separately'})
   def keepref(path):return {'path':str(Path(path).relative_to(OUT)),'sha256':sha(path)}
   kd={**decision_identity(env),'decision':'keep','reason':action.get('stop_reason','model_keep'),'checkpoint_ref':keepref(keep_checkpoint),'prediction_ref':keepref(kp['path']),'resource_ref':keepref(kr)}
   kh=digest(kd);kd['decision_digest']=kh;kd['submission_id']=submission_id(kd['episode_id'],task,1,kh);write(OUT/'runs'/task/'cloud-keep-decision.json',kd)
   keep_receipt=durable_send(store,adapter,kd);adapter.acknowledge(kd['submission_id']);durable_ack(store,kd['submission_id'],keep_receipt);adapter.close();write(OUT/'runs'/task/'cloud-keep-receipt.json',keep_receipt)
   # A separate rule episode supplies required industrial training; it never
   # substitutes its action for the model's already-acknowledged keep.
   env=dict(env,episode_id='episode-A-rule',batch_id='batch-A-rule-1');adapter=LocalFileAdapter('/inputs','/output','/output/platform/A-rule',[env],{'protocol':'L','labels_released_before_training':True});adapter.next_batch()
   action={'kind':'train','extra_epochs':1,'learning_rate_multiplier':.3,'batch_size':128,'source':'independent_rule_after_cloud_keep'}
 else:action={'kind':'train','extra_epochs':5 if task=='C' else 1,'learning_rate_multiplier':1 if task=='C' else .3,'batch_size':128}
 candidate_id='candidate-wp08-'+task+('-regression' if rule_mode else '');spec={'schema_version':1,'task_id':task,'round_id':1,'candidate_id':candidate_id,'attempt_id':candidate_id+'-1','source_root':'/inputs/packs','python_executable':sys.executable,'parent_checkpoint':parent,'parent_checkpoint_sha256':parenthash,'from_baseline':True,'train_manifest':man['train'],'selection_manifest':man['selection'],'learning_rate_multiplier':action['learning_rate_multiplier'],'extra_epochs':action['extra_epochs'],'batch_size':action['batch_size'],'budget':bound['train_process_caps'],'admission':bound['executor_admission'],'deadline_utc':dev.db.execute('select deadline_utc from configuration').fetchone()[0]}
 write(OUT/'runs'/task/'train-spec.json',spec);store.append_event({'event_id':'wp08-'+task+'-experiment-start','type':'wp08_experiment_start','task_id':task,'episode_id':'episode-'+task,'candidate_id':candidate_id,'attempt_id':candidate_id+'-1','spec_sha256':digest(spec)})
 train=record_attempt(store,task,'train','execute',spec,OUT/'runs'/task/'training');p=record_attempt(store,task,'parent-selection','predict',dict(pred_base,dataset_manifest=man['selection']),OUT/'runs'/task/'parent-prediction');q=record_attempt(store,task,'candidate-selection','predict',dict(pred_base,dataset_manifest=man['selection'],checkpoint_path=train['checkpoint_path'],checkpoint_sha256=train['checkpoint_sha256']),OUT/'runs'/task/'candidate-prediction')
 a=evaluate(task,man['selection'],p);b=evaluate(task,man['selection'],q);decision=gate(task,a,b,{'artifact_valid':True,'data_legal':True,'selection_legal':True,'budget_ok':True},cfg['gate_config']);write(OUT/'runs'/task/'evaluation.json',{'parent':a,'candidate':b,'gate':decision})
 selected=train['checkpoint_path'] if decision['decision']=='adopt_candidate' else parent;prediction=q if decision['decision']=='adopt_candidate' else p
 published=publish_checkpoint(task,selected,train if decision['decision']=='adopt_candidate' else None)
 projection=tracker.finish()
 if projection['status']!='projected':raise ValueError('offline projection failed')
 preliminary=cg()
 resource=write(OUT/'runs'/task/'resource.json',{'coverage':'whole container cgroup v2; snapshot before receipt; final accounting separately','cgroup_start':start,'cgroup_pre_receipt':preliminary,'wall_seconds':time.monotonic()-starttime,'tracking':projection})
 def ref(path):p=Path(path);return {'path':str(p.relative_to(OUT)),'sha256':sha(p)}
 d={**decision_identity(env),'decision':'adopt' if decision['decision']=='adopt_candidate' else 'keep','reason':decision['primary_reason'],'checkpoint_ref':ref(published),'prediction_ref':ref(prediction['path']),'resource_ref':ref(resource)}
 dh=digest(d);d['decision_digest']=dh;d['submission_id']=submission_id(d['episode_id'],task,1,dh);write(OUT/'runs'/task/'decision.json',d);receipt=durable_send(store,adapter,d)
 if d['decision']=='adopt' and not (OUT/'lost-ack-complete.json').exists():
  adapter.close();args=[sys.executable,'-B','-m','trainer_harness.integration.wp08_container','recover',task,d['submission_id']];child=subprocess.run(args,check=True,capture_output=True,text=True);write(OUT/'runs'/task/'recovery.json',json.loads(child.stdout));receipt=json.loads(child.stdout)['receipt'];write(OUT/'lost-ack-complete.json',{'task':task,'submission_id':d['submission_id']})
 else:adapter.acknowledge(d['submission_id']);adapter.close()
 durable_ack(store,d['submission_id'],receipt)
 write(OUT/'runs'/task/'receipt.json',receipt)
 end=cg();amount={'cpu_seconds':cpu(end)-cpu(start),'disk_bytes':max(0,disk(OUT)-startdisk),'peak_memory_bytes':int(end['memory.peak'])};unknown={}
 if dev.settle(reservation_id,amount,unknown)!='settled':raise ValueError('industrial package budget exceeded')
 write(OUT/'runs'/task/'resource-final.json',{'coverage':'whole cgroup v2 through receipt and ACK; model service device costs unknown','cgroup_end':end,'wall_seconds':time.monotonic()-starttime,'actual':amount})
 return {'task':task,'action':action,'gate':decision,'receipt':receipt,'resources':amount,'epochs':train['final_epochs']-train['initial_epochs'],'steps':train['final_steps']-train['initial_steps'],'prediction_rows':q['rows']}

def recover(task,sid):
 profiles=json.loads((INPUT/'profiles.json').read_text(encoding='utf8'))['profiles'];env=env_for(task,profiles[task]);decision=json.loads((OUT/'runs'/task/'decision.json').read_text(encoding='utf8'))
 env=dict(env,run_id=decision['run_id'],episode_id=decision['episode_id'],batch_id=decision['batch_id']);state=task
 if decision['episode_id']=='episode-A-rule':state='A-rule'
 a=LocalFileAdapter('/inputs','/output','/output/platform/'+state,[env],{'protocol':'L','labels_released_before_training':True});receipt=a.query(sid)
 if not receipt or receipt['status']!='accepted':raise ValueError('persisted receipt not found')
 a.acknowledge(sid);a.close();print(json.dumps({'receipt':receipt,'restarted_process':True,'retrained':False,'replayed_submit':False}))

def initialize_manifest(store,cfg,mode,run_id):
 identity=json.loads(Path('/config/runtime-identity-v3.json').read_text(encoding='utf8'))
 for path,expected in identity['container_source_sha256'].items():
  if sha(path)!=expected:raise ValueError('runtime source or contract identity mismatch: '+path)
 if sha('/config/requirements-linux.lock')!=identity['lock_sha256']:raise ValueError('dependency lock mismatch')
 if sha(CONFIG)!=identity['config_sha256'] or sha('/config/manifest-template.json')!=identity['template_sha256']:raise ValueError('trusted config/template hash mismatch')
 base=make_base_bundle()
 if base['sha256']!=identity['active_base_sha256']:raise ValueError('active policy differs from WP07 base')
 m=json.loads(Path('/config/manifest-template.json').read_text(encoding='utf8'));m.pop('manifest_sha256',None)
 m['run_id']=run_id
 if mode=='rule-a':m['industrial']['tasks']={'A':m['industrial']['tasks']['A']};m['runtime']['task_ids']=['A']
 source_ref={'version':'wp08-linux-v3','sha256':identity['combined_source_sha256']};contract_ref={'version':'provisional-local-v1','sha256':identity['contract_sha256']}
 m['environment'].update(code=source_ref,oci_digest=identity['linux_manifest_digest'].split(':')[-1],python=sys.version,os=__import__('platform').platform(),architecture=__import__('platform').machine(),lock_sha256=identity['lock_sha256'],blas='single-thread environment')
 m['data'].update(evidence_level='E',partitions='public released A/B/C; current envelope only',release_protocol='L',ordering='provisional file adapter order',time_constraints={'value':None,'reason':'official SDK release timing unknown'})
 m['policy']['policy_bundle']={'version':base['policy_id'],'sha256':base['sha256']};m['policy']['tools']=source_ref;m['policy']['platform_adapter']=contract_ref;m['policy']['contract']=contract_ref;m['policy']['budget_config']={'version':cfg['id'],'sha256':sha(CONFIG)}
 m['runtime'].update(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quotas=cfg['budgets'],capabilities={'local_adapter':'provisional-local-v1','mapping':'project-local only','official_sdk':'unconfigured','official_query':'unknown','official_resource_converter':'unknown','container_image_index':identity['image_index_digest'],'container_image_manifest':identity['linux_manifest_digest'],'trusted_identity_sha256':sha('/config/runtime-identity-v3.json'),'mode':mode},unknowns='official SDK, official platform timing and cloud device cost not established')
 m['trainer'].update(provider='fixed rule; no model request' if mode in ('rule-a','metadata') else 'cloud development bridge',endpoint={'value':None,'reason':'no model request in rule mode'} if mode in ('rule-a','metadata') else cfg['model_config']['base_url'])
 if mode in ('rule-a','metadata'):
  m['trainer']['adapter']='none; fixed rule'
  m['trainer']['timeout_retry']='no model request'
  for key in ('model_id','model_revision','sampler','template','tokenizer','temperature','top_p','max_tokens'):
   m['trainer'][key]={'value':None,'reason':'no model request in rule mode'}
 m['versions']['harness']=source_ref;m['versions']['industrial']={'version':'public-L-profile-v1','sha256':sha(INPUT/'profiles.json')};m['versions']['trainer']={'version':base['policy_id'],'sha256':base['sha256']}
 manifest=build_run_manifest(m);run_id=store.start_run(manifest);write(OUT/'run-manifest.json',manifest)
 return {'run_id':run_id,'manifest_sha256':manifest['manifest_sha256'],'contract_sha256':identity['contract_sha256'],'image_manifest_digest':identity['linux_manifest_digest']}

def main():
 mode=sys.argv[1] if len(sys.argv)>1 else 'run'
 if mode=='network-check':return network_check()
 if mode=='recover':return recover(sys.argv[2],sys.argv[3])
 if mode not in ('run','rule-a','metadata'):raise ValueError('unsupported mode')
 run_id='wp08-linux-v3-'+mode
 cfg=json.loads(CONFIG.read_text(encoding='utf8'));raw=(INPUT/'profiles.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=cfg['profile_sha256']:raise ValueError('profile hash mismatch')
 profiles=json.loads(raw)['profiles'];start=cg();store=RunStore(str(OUT/'run.sqlite'));manifest_info=initialize_manifest(store,cfg,mode,run_id)
 write(OUT/'start.json',{'status':'started','uid':os.getuid(),'python':sys.version,'cgroup':start,'config_sha256':sha(CONFIG),'profile_sha256':cfg['profile_sha256'],'mode':mode,'manifest':manifest_info,'network_isolation':'ordinary external egress unverified'})
 if os.environ.get('WP08_VALIDATE_IDENTITIES')=='1':
  manifest=json.loads((OUT/'run-manifest.json').read_text(encoding='utf8'));tasks=['A'] if mode=='rule-a' else ['A','B','C'];preview=[env_for(task,profiles[task],run_id) for task in tasks]
  drafts=[decision_identity(x) for x in preview]
  if manifest['run_id']!=run_id or manifest['runtime']['task_ids']!=tasks or any(x['run_id']!=run_id for x in preview+drafts):raise ValueError('manifest/envelope/decision run or task identity mismatch')
  result={'status':'identity_validated','mode':mode,'run_id':run_id,'tasks':tasks,'execution_tasks':[] if mode=='metadata' else tasks,'envelopes':preview,'decision_identity_drafts':drafts,'effects':'none; no batch/model/train/submit'}
  write(OUT/'identity-check.json',result);store.export_events(str(OUT/'events.jsonl'));store.close();print(json.dumps({'status':result['status'],'mode':mode,'run_id':run_id,'tasks':tasks}));return
 if mode=='metadata':
  store.export_events(str(OUT/'events.jsonl'));store.close();print(json.dumps({'status':'metadata_validated','manifest':manifest_info}));return
 if mode=='rule-a':
  prior=INPUT/'previous-development.sqlite';identity=json.loads(Path('/config/runtime-identity-v3.json').read_text(encoding='utf8'))
  if sha(prior)!=identity['prior_development_sha256']:raise ValueError('previous ledger copy differs')
  shutil.copyfile(prior,OUT/'development.sqlite')
 dev=DevelopmentLedger(OUT/'development.sqlite',cfg)
 if mode!='rule-a':dev.db.execute('UPDATE configuration SET started_utc=?,deadline_utc=? WHERE id=1',(cfg['package_start_utc'],cfg['package_deadline_utc']))
 store.connection.execute('CREATE TABLE IF NOT EXISTS wp08_outbox(submission_id TEXT PRIMARY KEY,payload_sha256 TEXT NOT NULL,payload_json TEXT NOT NULL,status TEXT NOT NULL,receipt_json TEXT)');tracker=OfflineTracker(str(OUT/'swanlab'),store);results=[]
 try:
  for task in ('A' if mode=='rule-a' else 'ABC'):results.append(selected_resource(task,profiles[task],store,tracker,dev,cfg,run_id,rule_mode=(mode=='rule-a')))
  final=cg();store.export_events(str(OUT/'events.jsonl'));write(OUT/'summary.json',{'status':'completed','tasks':results,'start_cgroup':start,'end_cgroup':final,'budget_remaining':dev.remaining(),'contract':'provisional local L; official SDK unconfigured','cloud_gpu_cost':'unknown','limitations':'public E; no official SDK, hidden score, generalization or full M3 claim'});print(json.dumps({'status':'completed','tasks':[x['task'] for x in results]}))
 except BaseException as e:
  store.export_events(str(OUT/'events-failed.jsonl'));write(OUT/'failure.json',{'status':'failed','error_type':type(e).__name__,'message':str(e),'cgroup':cg(),'remaining_reservations':'preserved; reconcile before any retry'});raise
 finally:store.close();dev.close()
if __name__=='__main__':main()
