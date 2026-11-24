"""WP07 package-wide reservations across proposal, probes and replay runs."""
from __future__ import annotations
import json,math,sqlite3,time,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
from trainer_harness.runtime._common import canonical,digest

class DevelopmentLedger:
 def __init__(self,path,config):
  self.path=Path(path).resolve(); self.path.parent.mkdir(parents=True,exist_ok=True)
  self.db=sqlite3.connect(self.path,isolation_level=None,timeout=30);self.db.execute('PRAGMA journal_mode=DELETE');self.db.execute('PRAGMA synchronous=EXTRA')
  self.db.execute('CREATE TABLE IF NOT EXISTS configuration(id INTEGER PRIMARY KEY CHECK(id=1), config_json TEXT NOT NULL, config_sha256 TEXT NOT NULL, started_utc TEXT NOT NULL, deadline_utc TEXT NOT NULL)')
  self.db.execute('CREATE TABLE IF NOT EXISTS reservations(id TEXT PRIMARY KEY, phase TEXT NOT NULL, estimate_json TEXT NOT NULL, actual_json TEXT, unknown_json TEXT, status TEXT NOT NULL)')
  self.db.execute('CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,event_json TEXT NOT NULL,event_sha256 TEXT NOT NULL)')
  self.config=config;raw=canonical(config); row=self.db.execute('SELECT config_json FROM configuration WHERE id=1').fetchone()
  if row and row[0]!=raw:raise ValueError('development budget configuration changed')
  if not row:
   now=datetime.now(timezone.utc);end=now+timedelta(seconds=config['budgets']['development_wall_seconds'])
   self.db.execute('INSERT INTO configuration VALUES (1,?,?,?,?)',(raw,digest(config),now.isoformat(),end.isoformat()))
 def _event(self,event):self.db.execute('INSERT INTO events(event_json,event_sha256) VALUES(?,?)',(canonical(event),digest(event)))
 def remaining(self):
  caps=self.config['budgets'];limits={'calls':caps['model']['calls'],'input_tokens':caps['model']['input_tokens'],'output_tokens':caps['model']['output_tokens'],'tokens':caps['model']['total_tokens'],'model_wall_seconds':caps['model']['wall_seconds'],'cpu_seconds':caps['industrial']['cpu_seconds'],'disk_bytes':caps['industrial']['disk_bytes']}
  used={d:0 for d in limits}
  for est,actual,unknown,status in self.db.execute('SELECT estimate_json,actual_json,unknown_json,status FROM reservations'):
   if status in ('unknown','exceeded'):raise ValueError('unreconciled development cost blocks further action')
   values=json.loads(est if status=='reserved' else actual)
   for d in used:used[d]+=values.get(d,0)
  deadline=datetime.fromisoformat(self.db.execute('SELECT deadline_utc FROM configuration WHERE id=1').fetchone()[0])
  remaining={d:limits[d]-used[d] for d in limits};remaining['development_wall_seconds']=max(0,(deadline-datetime.now(timezone.utc)).total_seconds());remaining['peak_memory_bytes']=caps['industrial']['peak_memory_bytes']
  return remaining
 def reserve(self,identity,phase,amounts,evidence):
  allowed={'calls','input_tokens','output_tokens','tokens','model_wall_seconds','cpu_seconds','disk_bytes','peak_memory_bytes'}
  if not identity or not isinstance(amounts,dict) or set(amounts)-allowed or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in amounts.values()):raise ValueError('invalid reservation')
  self.db.execute('BEGIN IMMEDIATE')
  try:
   if self.db.execute('SELECT 1 FROM reservations WHERE id=?',(identity,)).fetchone():raise ValueError('duplicate effect identity; no retry')
   if self.db.execute("SELECT 1 FROM reservations WHERE phase=? AND status='reserved'",(phase,)).fetchone():raise ValueError('previous same-phase reservation unresolved')
   remain=self.remaining()
   required_wall = amounts.get('model_wall_seconds', evidence.get('wall_bound_seconds',0))
   if remain['development_wall_seconds']<=required_wall or any(v>remain[d] for d,v in amounts.items()):raise ValueError('aggregate development budget or deadline rejected')
   self.db.execute('INSERT INTO reservations VALUES (?,?,?,?,?,?)',(identity,phase,canonical(amounts),None,None,'reserved'));self._event({'type':'development_reserve','id':identity,'phase':phase,'amounts':amounts,'evidence':evidence});self.db.execute('COMMIT')
  except BaseException:self.db.execute('ROLLBACK');raise
  return identity
 def settle(self,identity,actual,unknown=None):
  unknown=unknown or {}; self.db.execute('BEGIN IMMEDIATE')
  try:
   row=self.db.execute('SELECT estimate_json,status FROM reservations WHERE id=?',(identity,)).fetchone()
   if not row or row[1]!='reserved':raise ValueError('reservation not active')
   estimate=json.loads(row[0]);missing=set(estimate)-set(actual)-set(unknown)
   if missing:raise ValueError('all reserved dimensions need actual or explicit unknown')
   if any(k not in estimate or type(v) not in (int,float) or not math.isfinite(v) or v<0 for k,v in actual.items()):raise ValueError('invalid actual amounts')
   exceeded=any(v>estimate[k] for k,v in actual.items()); status='exceeded' if exceeded else 'unknown' if unknown else 'settled'
   self.db.execute('UPDATE reservations SET actual_json=?,unknown_json=?,status=? WHERE id=?',(canonical(actual),canonical(unknown),status,identity));self._event({'type':'development_settlement','id':identity,'actual':actual,'unknown':unknown,'status':status});self.db.execute('COMMIT');return status
  except BaseException:self.db.execute('ROLLBACK');raise
 def close(self):self.db.close()
