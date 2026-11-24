"""Reviewable provisional local file platform, not an official SDK binding."""
from __future__ import annotations
import hashlib,json,math,os,re,sqlite3
from pathlib import Path
from datetime import datetime,timezone

CONTRACT='provisional-local-v1'
def canonical(v): return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(v): return hashlib.sha256(canonical(v).encode()).hexdigest()
def file_digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()
def _sha(s): return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None
def _ident(s): return isinstance(s,str) and 0<len(s)<=200 and re.fullmatch('[A-Za-z0-9_.-]+',s) is not None
def submission_id(episode_id,task_id,round_id,decision_digest):
 if not _ident(episode_id) or task_id not in ('A','B','C') or type(round_id) is not int or round_id<1 or not _sha(decision_digest): raise ValueError('invalid submission identity')
 return 'submission-'+digest([episode_id,task_id,round_id,decision_digest])
def _path(root,relative):
 if not isinstance(relative,str) or not relative or '\\' in relative: raise ValueError('invalid relative path')
 p=Path(relative)
 if p.is_absolute() or any(x in ('.','..') for x in p.parts): raise ValueError('path outside root')
 path=root
 for part in p.parts:
  path=path/part
  if path.is_symlink(): raise ValueError('symlink rejected')
 resolved=path.resolve(strict=True)
 if not resolved.is_relative_to(root) or not resolved.is_file(): raise ValueError('path outside root')
 return resolved

class LocalFileAdapter:
 def __init__(self, input_root, output_root, state_dir, envelopes, assumptions):
  if assumptions != {'labels_released_before_training':True,'protocol':'L'}: raise ValueError('explicit L assumptions required')
  self.input_root=Path(input_root).resolve(strict=True); self.output_root=Path(output_root).resolve(strict=True)
  if not isinstance(envelopes,list) or not envelopes: raise ValueError('batch list required')
  # Reject unsupported protocols before reading any dataset or touching persistent state.
  if any(not isinstance(x,dict) or x.get('protocol')!='L' for x in envelopes): raise ValueError('unsupported_protocol')
  self.envelopes=json.loads(canonical(envelopes))
  self.plan_hash=digest(self.envelopes)
  state=Path(state_dir); state.mkdir(parents=True,exist_ok=True)
  self.db=sqlite3.connect(state/'platform.sqlite',timeout=30,isolation_level=None)
  self.db.execute('PRAGMA journal_mode=DELETE'); self.db.execute('PRAGMA synchronous=FULL')
  self.db.executescript('CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL); CREATE TABLE IF NOT EXISTS batch(idx INTEGER PRIMARY KEY,envelope_hash TEXT NOT NULL,status TEXT NOT NULL); CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY,payload_hash TEXT NOT NULL,payload TEXT NOT NULL,receipt TEXT NOT NULL,batch_idx INTEGER NOT NULL UNIQUE); CREATE TABLE IF NOT EXISTS samples(task TEXT NOT NULL,purpose TEXT NOT NULL,sample_id TEXT NOT NULL,content_hash TEXT NOT NULL,PRIMARY KEY(task,purpose,sample_id));')
  old=self.db.execute("SELECT v FROM meta WHERE k='plan_hash'").fetchone()
  if old and old[0]!=self.plan_hash: raise ValueError('batch plan identity changed')
  self.db.execute("INSERT OR IGNORE INTO meta VALUES('plan_hash',?)",(self.plan_hash,))
 def close(self): self.db.close()
 def capabilities(self): return {'contract_id':CONTRACT,'provider':'local_file','supports_query':True,'idempotent_submission':True,'protocols':['L'],'official_sdk':'unconfigured','official_query':'unknown','official_idempotency':'unknown','official_resource_converter':'unknown'}
 def _manifest(self,m,purpose,round_id):
  keys={'path','sha256','bytes','rows','purpose','label_status','released_round','allowed_train','allowed_selection','allowed_final'}
  if not isinstance(m,dict) or set(m)!=keys or m['purpose']!=purpose or m['label_status']!='released' or m['allowed_final'] is not False or m['allowed_train'] is not (purpose=='train') or m['allowed_selection'] is not (purpose=='selection') or type(m['released_round']) is not int or not 0<=m['released_round']<=round_id or type(m['bytes']) is not int or m['bytes']<1 or type(m['rows']) is not int or m['rows']<1 or not _sha(m['sha256']): raise ValueError('invalid data rights')
  if purpose=='new' and m['released_round'] != round_id: raise ValueError('new data must belong to current release')
  p=_path(self.input_root,m['path'])
  if p.stat().st_size!=m['bytes'] or file_digest(p)!=m['sha256']: raise ValueError('data content mismatch')
  samples={}
  with p.open(encoding='utf-8') as f:
   for line in f:
    row=json.loads(line)
    if not isinstance(row,dict) or 'id' not in row or 'answer' not in row or not isinstance(row['id'],(str,int)) or isinstance(row['id'],bool): raise ValueError('invalid released row')
    answer=row['answer']
    if answer is None or isinstance(answer,bool) or not isinstance(answer,(str,int,float)) or (isinstance(answer,str) and not answer.strip()) or (isinstance(answer,float) and not math.isfinite(answer)): raise ValueError('label is missing or invalid')
    sid=str(row['id']); sha=digest(row)
    if not sid or sid in samples: raise ValueError('duplicate sample id')
    samples[sid]=sha
  if len(samples)!=m['rows']: raise ValueError('row count mismatch')
  return samples
 def next_batch(self):
  rows=self.db.execute('SELECT idx,status FROM batch ORDER BY idx').fetchall()
  if rows and rows[-1][1]!='acknowledged': raise ValueError('previous batch awaiting acknowledgement')
  idx=len(rows)
  if idx>=len(self.envelopes): return None
  x=self.envelopes[idx]
  keys={'contract_version','run_id','episode_id','task_id','round_id','batch_id','protocol','parent_checkpoint_sha256','train_manifest','selection_manifest'}
  optional={'new_manifest','reference_manifest'}
  if not keys.issubset(x) or set(x)-keys-optional or x['contract_version']!=CONTRACT or any(not _ident(x[k]) for k in ('run_id','episode_id','batch_id')) or x['task_id'] not in ('A','B','C') or type(x['round_id']) is not int or x['round_id']<1 or not _sha(x['parent_checkpoint_sha256']): raise ValueError('invalid batch envelope')
  # This local contract represents one episode; no hidden data may be enumerated here.
  if idx:
   previous=self.db.execute('SELECT receipt FROM receipts WHERE batch_idx=?',(idx-1,)).fetchone()
   if not previous or json.loads(previous[0])['checkpoint_sha256']!=x['parent_checkpoint_sha256']: raise ValueError('parent continuity mismatch')
  if idx and (x['run_id']!=self.envelopes[idx-1]['run_id'] or x['episode_id']!=self.envelopes[idx-1]['episode_id'] or x['task_id']!=self.envelopes[idx-1]['task_id'] or x['batch_id'] in {b['batch_id'] for b in self.envelopes[:idx]} or x['round_id']!=self.envelopes[idx-1]['round_id']+1): raise ValueError('round order mismatch')
  train=self._manifest(x['train_manifest'],'train',x['round_id']); selection=self._manifest(x['selection_manifest'],'selection',x['round_id'])
  if set(train)&set(selection): raise ValueError('train selection sample overlap')
  for purpose in ('new','reference'):
   if purpose+'_manifest' in x: self._manifest(x[purpose+'_manifest'],purpose,x['round_id'])
  self.db.execute('BEGIN IMMEDIATE')
  try:
   for purpose,items in (('train',train),('selection',selection)):
    for sid,sha in items.items():
     old=self.db.execute('SELECT content_hash FROM samples WHERE task=? AND purpose=? AND sample_id=?',(x['task_id'],purpose,sid)).fetchone()
     if old and old[0]!=sha: raise ValueError('sample identity conflict')
     self.db.execute('INSERT OR IGNORE INTO samples VALUES(?,?,?,?)',(x['task_id'],purpose,sid,sha))
   self.db.execute('INSERT INTO batch VALUES(?,?,?)',(idx,digest(x),'released')); self.db.execute('COMMIT')
  except BaseException: self.db.execute('ROLLBACK'); raise
  return json.loads(canonical(x))
 def submit(self,decision):
  keys={'contract_version','run_id','episode_id','task_id','round_id','batch_id','submission_id','decision_digest','parent_checkpoint_sha256','decision','reason','checkpoint_ref','prediction_ref','resource_ref'}
  if not isinstance(decision,dict) or set(decision)!=keys: raise ValueError('invalid decision envelope')
  d=dict(decision); sid=d.pop('submission_id'); claimed=d.pop('decision_digest')
  if not _sha(claimed) or digest(d)!=claimed or sid!=submission_id(d['episode_id'],d['task_id'],d['round_id'],claimed): raise ValueError('decision identity mismatch')
  payload_hash=digest(decision)
  existing=self.db.execute('SELECT payload_hash,receipt FROM receipts WHERE id=?',(sid,)).fetchone()
  if existing:
   if existing[0]!=payload_hash: raise ValueError('submission identity conflict')
   return json.loads(existing[1])
  current=self.db.execute('SELECT idx,status FROM batch ORDER BY idx DESC LIMIT 1').fetchone()
  if not current or current[1]!='released': raise ValueError('no released batch')
  idx=current[0]; x=self.envelopes[idx]
  if any(decision[k]!=x[k] for k in ('contract_version','run_id','episode_id','task_id','round_id','batch_id','parent_checkpoint_sha256')): raise ValueError('decision batch mismatch')
  if decision['decision'] not in ('adopt','keep') or not isinstance(decision['reason'],str) or not decision['reason'] or len(decision['reason'])>400: raise ValueError('invalid decision')
  for key in ('checkpoint_ref','prediction_ref','resource_ref'):
   ref=decision[key]
   if not isinstance(ref,dict) or set(ref)!={'path','sha256'} or not _sha(ref['sha256']): raise ValueError('invalid artifact ref')
   if file_digest(_path(self.output_root,ref['path']))!=ref['sha256']: raise ValueError('artifact hash mismatch')
  if decision['decision']=='keep' and decision['checkpoint_ref']['sha256']!=x['parent_checkpoint_sha256']: raise ValueError('keep must retain parent')
  if decision['decision']=='adopt' and decision['checkpoint_ref']['sha256']==x['parent_checkpoint_sha256']: raise ValueError('adopt must identify a different candidate')
  receipt={'contract_version':CONTRACT,'submission_id':sid,'payload_sha256':payload_hash,'status':'accepted','checkpoint_sha256':decision['checkpoint_ref']['sha256'],'source':'local_file','accepted_utc':datetime.now(timezone.utc).isoformat()}
  self.db.execute('BEGIN IMMEDIATE')
  try:
   self.db.execute('INSERT INTO receipts VALUES(?,?,?,?,?)',(sid,payload_hash,canonical(decision),canonical(receipt),idx)); self.db.execute("UPDATE batch SET status='receipt_pending_ack' WHERE idx=? AND status='released'",(idx,)); self.db.execute('COMMIT')
  except BaseException: self.db.execute('ROLLBACK'); raise
  return receipt
 def query(self,submission_id):
  if not isinstance(submission_id,str) or not re.fullmatch('submission-[0-9a-f]{64}',submission_id): raise ValueError('invalid submission_id')
  row=self.db.execute('SELECT receipt FROM receipts WHERE id=?',(submission_id,)).fetchone()
  return json.loads(row[0]) if row else None
 def acknowledge(self,submission_id):
  receipt=self.query(submission_id)
  if receipt is None: raise ValueError('receipt unknown')
  self.db.execute("UPDATE batch SET status='acknowledged' WHERE idx=(SELECT batch_idx FROM receipts WHERE id=?) AND status='receipt_pending_ack'",(submission_id,))
  return receipt
