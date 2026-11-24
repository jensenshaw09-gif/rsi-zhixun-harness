"""Re-project six already completed WP06 candidates; never runs a model or trainer."""
from pathlib import Path
import hashlib,json,sqlite3,time,sys
from datetime import datetime,timezone
from trainer_harness.runtime.store import RunStore
from trainer_harness.tracking.offline import OfflineTracker
from trainer_harness.integration.measurement import RoundMeasurement
from trainer_harness.runtime._common import digest
mode=sys.argv[1] if len(sys.argv)>1 else 'wp06'
if mode == 'wp06':
 root=Path('artifacts/wp06/cloud-20261113-v2').resolve();dest=root/'swanlab-v3'; expected_candidates,expected_epochs=6,18
elif mode == 'm1':
 config=json.loads(Path('configs/inner/replay/main.json').read_text(encoding='utf8'));root=Path(config['output_dir']).resolve();dest=Path('artifacts/wp06/m1-logging-correction').resolve();expected_candidates,expected_epochs=30,30
else:raise ValueError('unknown projection mode')
if dest.exists(): raise ValueError('projection destination already exists; reconcile before retry')
old_map=root/'swanlab/event-map.json';old_db=root/'run.sqlite'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={'original_db_sha256':sha(old_db),'old_map_sha256':sha(old_map)}
dest.mkdir();timer=RoundMeasurement(dest); t0=time.monotonic(); s=RunStore(str(dest/'projection.sqlite'))
try:
 source=sqlite3.connect(f'file:{old_db.as_posix()}?mode=ro',uri=True)
 rows=source.execute('select event_json,event_sha256 from events order by rowid').fetchall();source.close()
 copied=[]
 for raw,expected in rows:
  e=json.loads(raw)
  if digest(e)!=expected: raise ValueError('source event hash mismatch')
  if e.get('type')=='integration_executor_lifecycle' and e.get('operation_id')=='train':
   s.append_event(e);copied.append(e['event_id'])
 tracker=OfflineTracker(str(dest),s)
 derived=list(tracker._events())
 epoch=[e for e in derived if e.get('event_type')=='epoch_history']
 if len(epoch)!=expected_epochs or len({e.get('candidate_id') for e in epoch})!=expected_candidates:raise ValueError('unexpected real epoch or candidate count')
 (dest/'derived-projection-events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for e in derived),encoding='utf8')
 first=tracker.finish();second=tracker.finish()
 if first['status']!='projected' or second['status']!='projected' or second['retries']:raise ValueError('projection failed or second finish was not idempotent')
 snapshot=timer.finish();timer=None
 result={'status':'projected','scope':'post-hoc imported after actual industrial finish; no inference, training or prediction','projection_version':'wp06-imported-history-v1','started_utc':datetime.fromtimestamp(time.time()-(time.monotonic()-t0),timezone.utc).isoformat(),'wall_seconds':time.monotonic()-t0,'resource_sample':snapshot,'original':before,'after':{'original_db_sha256':sha(old_db),'old_map_sha256':sha(old_map)},'copied_source_event_ids':copied,'candidates':len({e.get('candidate_id') for e in epoch}),'epochs':len(epoch),'first':first,'second':second,'projection_sqlite':str(dest/'projection.sqlite'),'derived_events':str(dest/'derived-projection-events.jsonl'),'device_cost':'unknown; no external model call'}
 if result['original']!=result['after']:raise ValueError('original files changed during projection')
 (dest/'projection-report.json').write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'status':result['status'],'epochs':len(epoch),'candidates':result['candidates'],'wall_seconds':result['wall_seconds'],'unchanged':True}))
finally:
 if timer is not None:timer.finish()
 s.close()
