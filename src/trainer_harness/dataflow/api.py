"""Released-row identity store for public engineering replay."""
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3

MAX_INPUT = 134217728
ENGINEERING_MAX = 67108864
MEASURED_ROW_CAP = {'A':445,'B':7032,'C':113089}

def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def entity(task, row):
    m = row['meta']
    if task == 'A': return str(m['source_batch'])
    if task == 'B': return str(m['bearing'])
    if task == 'C': return json.dumps([m['source_subset'], m['unit']], separators=(',', ':'))
    raise ValueError('unknown task')

def manifest(task, purpose, path, count, entities, released_round, **extra):
    path = Path(path).resolve(); sha = digest(path)
    return dict(schema_version=1, manifest_id=sha, task_id=task, purpose=purpose,
        path=str(path), sha256=sha, rows=count, bytes=path.stat().st_size,
        entity_ids=sorted(entities), evidence_level='E', seen_by_initial_checkpoint=True,
        allowed_train=purpose in ('received','train','new','reference'),
        allowed_selection=purpose=='selection', allowed_final=False,
        label_status='released', released_round=released_round, **extra)

def verify_input(m, maximum):
    p = Path(m['path'])
    if not p.is_file() or p.is_symlink() or p.stat().st_size > maximum:
        raise ValueError('invalid file or input exceeds limit')
    if p.stat().st_size != m['bytes'] or digest(p) != m['sha256']:
        raise ValueError('manifest hash/size mismatch')
    return p

def write_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if digest(path) != hashlib.sha256(data).hexdigest(): raise ValueError('immutable path collision')
    else:
        with path.open('xb') as f: f.write(data)

class HistoryStore:
    def __init__(self, root: str, config: dict):
        self.root = Path(root).resolve(); self.root.mkdir(parents=True, exist_ok=True)
        self.maximum = min(config.get('max_input_bytes', MAX_INPUT), MAX_INPUT)
        self.byte_cap = min(config.get('engineering_max_bytes', ENGINEERING_MAX), ENGINEERING_MAX)
        self.policy = config.get('history_policy', {})
        if self.policy.get('mode') not in ('full_unique','bounded_recent') or not isinstance(self.policy.get('max_rows'), dict) or any(type(self.policy['max_rows'].get(t)) is not int or self.policy['max_rows'][t] < 1 for t in ('A','B','C')):
            raise ValueError('predeclared mode and measured row cap required')
        if any(self.policy['max_rows'][t] > MEASURED_ROW_CAP[t] for t in MEASURED_ROW_CAP):
            raise ValueError('row cap exceeds measured original-loader limit')
        self.db = sqlite3.connect(str(self.root/'history.sqlite'))
        self.db.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, policy BLOB)')
        frozen = canonical({'policy':self.policy,'max_input':self.maximum,'byte_cap':self.byte_cap})
        old = self.db.execute('SELECT policy FROM settings WHERE id=1').fetchone()
        if old and old[0] != frozen: raise ValueError('history configuration changed')
        self.db.execute('INSERT OR IGNORE INTO settings VALUES (1,?)', (frozen,))
        self.db.execute('CREATE TABLE IF NOT EXISTS samples (task TEXT,id TEXT,source TEXT,content BLOB,released INTEGER,entity TEXT,PRIMARY KEY(task,id))')
        self.db.execute('CREATE TABLE IF NOT EXISTS release_watermark (task TEXT PRIMARY KEY, round_id INTEGER NOT NULL)')
        # Migration from stores created before the watermark existed must not expose
        # already committed future rows under an earlier round after a restart.
        self.db.execute('INSERT OR IGNORE INTO release_watermark SELECT task, max(released) FROM samples GROUP BY task')
        self.db.commit()

    def receive(self, task_id: str, round_id: int, manifest: dict) -> dict:
        if task_id not in ('A','B','C') or type(round_id) is not int or round_id < 1: raise ValueError('bad task/round')
        def reject(reason):
            return dict(status='conflict',train_manifest=None,new_manifest=None,duplicates=0,reason=reason)
        if (manifest.get('purpose') not in ('received','train','new','reference')
                or manifest.get('allowed_train') is not True
                or manifest.get('allowed_selection') is not False
                or manifest.get('allowed_final') is not False
                or manifest.get('label_status') != 'released'):
            return reject('manifest lacks exclusive released training rights')
        release = manifest.get('released_round')
        if manifest.get('task_id') != task_id or type(release) is not int or release < 0 or release > round_id:
            return reject('future, missing or wrong task release')
        path = verify_input(manifest, self.maximum)
        source = manifest.get('source_version')
        if not isinstance(source,str) or not source: raise ValueError('source_version required')
        duplicates = 0; new_ids = []
        try:
            self.db.execute('BEGIN IMMEDIATE')
            watermark = self.db.execute('SELECT round_id FROM release_watermark WHERE task=?',(task_id,)).fetchone()
            if watermark and round_id < watermark[0]:
                self.db.rollback()
                return reject('stale round precedes persisted release watermark')
            sources = self.db.execute('SELECT DISTINCT source FROM samples WHERE task=? LIMIT 2',(task_id,)).fetchall()
            if sources and sources != [(source,)]:
                self.db.rollback()
                return reject('source version differs from released history')
            with path.open('rb') as f:
                for line in f:
                    row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
                    if set(row) != {'id','inputs','answer','meta'} or not isinstance(row['id'],str) or not row['id']: raise ValueError('invalid row')
                    content = canonical(row)+b'\n'; ent = entity(task_id,row)
                    prior = self.db.execute('SELECT source,content FROM samples WHERE task=? AND id=?',(task_id,row['id'])).fetchone()
                    if prior:
                        if prior != (source,content):
                            self.db.rollback()
                            return dict(status='conflict',train_manifest=None,new_manifest=None,duplicates=duplicates,reason='same ID has altered content or source version')
                        duplicates += 1
                    else:
                        self.db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?)',(task_id,row['id'],source,content,round_id,ent))
                        new_ids.append(row['id'])
            self.db.execute('INSERT INTO release_watermark VALUES (?,?) ON CONFLICT(task) DO UPDATE SET round_id=max(round_id,excluded.round_id)',(task_id,round_id))
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        count,size = self.db.execute('SELECT count(*),coalesce(sum(length(content)),0) FROM samples WHERE task=?',(task_id,)).fetchone()
        if self.policy['mode']=='full_unique' and (count > self.policy['max_rows'][task_id] or size > self.byte_cap):
            return dict(status='capacity_exceeded',train_manifest=None,new_manifest=None,duplicates=duplicates,reason='full_unique exceeds row/byte cap',unique_rows=count)
        order = 'released DESC,entity,id' if self.policy['mode']=='bounded_recent' else 'released,entity,id'
        selected=[]; used=0; entities=set()
        for ident,raw,ent in self.db.execute('SELECT id,content,entity FROM samples WHERE task=? ORDER BY '+order,(task_id,)):
            if len(selected)>=self.policy['max_rows'][task_id] or used+len(raw)>self.byte_cap: continue
            selected.append((ident,raw,ent)); used+=len(raw); entities.add(ent)
        if not selected:
            return dict(status='capacity_exceeded',train_manifest=None,new_manifest=None,duplicates=duplicates,reason='no row fits predeclared capacity',unique_rows=count)
        data=b''.join(r for _,r,_ in selected); key=hashlib.sha256(data).hexdigest()
        train=self.root/('train-'+task_id+'-'+key+'.jsonl'); write_once(train,data)
        new_set=set(new_ids); added=[(i,r,e) for i,r,e in selected if i in new_set]
        new_data=b''.join(r for _,r,_ in added); nk=hashlib.sha256(new_data).hexdigest()
        new=self.root/('new-'+task_id+'-'+nk+'.jsonl'); write_once(new,new_data)
        common=dict(source_version=source,history_policy=self.policy,discarded_rows=count-len(selected),unique_rows=count)
        return dict(status='ok',train_manifest=globals()['manifest'](task_id,'train',train,len(selected),entities,round_id,**common),
            new_manifest=globals()['manifest'](task_id,'new',new,len(added),{e for _,_,e in added},round_id,**common),
            duplicates=duplicates,reason=None,unique_rows=count)


# Source identities were independently audited in WP01; recheck bytes on every plan.
PACKS={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
HASHES={
'A':('c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0','6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee','fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757'),
'B':('71b2663fffd3d7ef6dca8a7b3feb31c3feb96c57f385335d03041a5fa431054a','23673a66bc22a166bf2f47b18f9c9d594f7e66a9aad88ddbccbcaea2310d9eb3','c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4'),
'C':('fcfaeaf1e50a0cc01766dfba5fd34c7369f1fe14bf583111837e847865fac281','0cc747f9998c5d7ee1e4eac6aec0db9f5ed4d2de149a1b1cbe689cce6b6aaca7','98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e')}

def _inventory(task,path):
    ids=set(); entities=set(); rows=0
    with path.open('rb') as f:
        for line in f:
            row=json.loads(line); ident=row['id']
            if ident in ids: raise ValueError('duplicate source id')
            ids.add(ident); entities.add(entity(task,row)); rows+=1
    return ids,entities,rows

def prepare_replay(config: dict, output_dir: str) -> dict:
    if config.get('tasks') != ['A','B','C'] or config.get('rounds') != 10 or config.get('protocol','L') not in ('L','P') or config.get('evidence_level') != 'E':
        raise ValueError('requires A/B/C, ten rounds, E and L/P')
    if config.get('max_input_bytes') != MAX_INPUT or config.get('engineering_max_bytes') != ENGINEERING_MAX:
        raise ValueError('frozen official/engineering byte limits required')
    out=Path(output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    if (out/'replay-manifest.json').exists(): raise ValueError('output already frozen')
    store=HistoryStore(str(out/'history'),config); tasks={}
    for task in config['tasks']:
        root=Path(config['source_root'])/PACKS[task]
        train=root/'public/train.jsonl'; val=root/'public/validation.jsonl'; checkpoint=root/'checkpoint.npz'
        for path,expected in zip((train,val,checkpoint),HASHES[task]):
            if digest(path)!=expected: raise ValueError('source bytes differ from WP01: '+str(path))
        train_ids,train_entities,n=_inventory(task,train)
        val_ids,val_entities,vn=_inventory(task,val)
        if train_ids & val_ids or train_entities & val_entities: raise ValueError('selection overlap')
        selection=manifest(task,'selection',val,vn,val_entities,0,source_version=HASHES[task][1])
        # Sort by within-entity time, with entity and ID as deterministic tie breakers.
        stage=sqlite3.connect(str(out/(task+'-order.sqlite')))
        stage.execute('CREATE TABLE rows (time INTEGER,entity TEXT,id TEXT,content BLOB)')
        with train.open('rb') as f:
            for raw in f:
                row=json.loads(raw); m=row['meta']
                t=m['source_index'] if task=='A' else m['snapshot'] if task=='B' else m['cycle']
                stage.execute('INSERT INTO rows VALUES (?,?,?,?)',(t,entity(task,row),row['id'],canonical(row)+b'\n'))
        stage.execute('CREATE UNIQUE INDEX row_id ON rows(id)')
        stage.commit()
        cursor=stage.execute('SELECT entity,content FROM rows ORDER BY time,entity,id')
        rounds=[]
        for i in range(1,11):
            size=(n*i//10)-(n*(i-1)//10)
            batch=cursor.fetchmany(size); data=b''.join(raw for _,raw in batch)
            path=out/task/('received-%02d.jsonl'%i); write_once(path,data)
            received=manifest(task,'received',path,size,{e for e,_ in batch},i,source_version=HASHES[task][0])
            result=store.receive(task,i,received)
            if result['status'] != 'ok': raise ValueError('history failed: '+str(result))
            round_data=dict(task_id=task,round_id=i,protocol=config.get('protocol','L'),
                received_manifest=received,train_manifest=result['train_manifest'],
                new_manifest=result['new_manifest'],selection_manifest=selection,reference_manifest=None)
            if config.get('protocol','L') == 'P':
                observation=out/task/('observation-%02d.jsonl'%i)
                observation_data=b''.join(canonical({'id':row['id'],'inputs':row['inputs']})+b'\n' for row in (json.loads(raw) for _,raw in batch))
                write_once(observation,observation_data)
                round_data.update(observation_path=str(observation.resolve()),observation_sha256=digest(observation))
            rounds.append(round_data)
        stage.close()
        reference=rounds[0]['new_manifest'].copy(); reference['purpose']='reference'
        for r in rounds: r['reference_manifest']=reference
        tasks[task]=dict(initial_checkpoint=str(checkpoint.resolve()),initial_checkpoint_sha256=HASHES[task][2],
            reference_manifest=reference,selection_manifest=selection,rounds=rounds)
    store.db.close()
    result=dict(schema_version=1,config_sha256=hashlib.sha256(canonical(config)).hexdigest(),tasks=tasks,
        unverified=['V absent: public checkpoint exposure prevents unseen generalization claims',
          'selection is public development data, not a final blind test',
          'real event timestamps unknown; order is synthetic engineering order',
          'official SDK, Linux 4CPU/8GB, cloud SwanLab not verified'])
    write_once(out/'replay-manifest.json',canonical(result)+b'\n')
    return result

def visible_round(plan: dict, task_id: str, round_id: int) -> dict:
    """Only current release; P withholds all label-bearing manifests until sealed."""
    r=plan['tasks'][task_id]['rounds'][round_id-1]
    if r['round_id'] != round_id: raise ValueError('round mismatch')
    if r['protocol']=='P':
        return {'task_id':task_id,'round_id':round_id,'protocol':'P','label_status':'unavailable',
                'observation_path':r['observation_path'],'observation_sha256':r['observation_sha256']}
    return dict(r)

def seal_prediction_then_release(plan: dict, task_id: str, round_id: int, prediction_manifest: dict) -> dict:
    """P fixture requires a pre-existing immutable prediction bound to current input/model."""
    r=plan['tasks'][task_id]['rounds'][round_id-1]
    if r['protocol']!='P': raise ValueError('P required')
    prediction_path=Path(prediction_manifest['path'])
    if (not prediction_path.is_file() or prediction_path.is_symlink() or prediction_path.stat().st_size > MAX_INPUT
            or digest(prediction_path) != prediction_manifest['sha256']):
        raise ValueError('prediction file invalid')
    if 'bytes' in prediction_manifest and prediction_manifest['bytes'] != prediction_path.stat().st_size:
        raise ValueError('prediction size mismatch')
    count=0
    with open(r['observation_path'],encoding='utf-8') as obs, prediction_path.open(encoding='utf-8') as pred:
        for expected, actual in itertools.zip_longest(obs,pred):
            if expected is None or actual is None: raise ValueError('prediction coverage mismatch')
            original=json.loads(expected); result=json.loads(actual)
            if result.get('request_seq') != count or result.get('sample_id') != original['id'] or 'payload' not in result:
                raise ValueError('prediction identity mismatch')
            count+=1
    if prediction_manifest.get('rows') != count: raise ValueError('prediction count mismatch')
    checkpoint=prediction_manifest.get('checkpoint_sha256')
    if (prediction_manifest.get('status') != 'completed' or prediction_manifest.get('dataset_sha256') != r['observation_sha256']
            or not isinstance(checkpoint,str) or len(checkpoint)!=64 or any(c not in '0123456789abcdef' for c in checkpoint)):
        raise ValueError('prediction is not bound to observed inputs and checkpoint')
    seal={'schema_version':1,'task_id':task_id,'round_id':round_id,'prediction':prediction_manifest}
    seal_path=Path(r['observation_path']).with_name('prediction-seal-%02d.json'%round_id)
    write_once(seal_path,canonical(seal)+b'\n')
    return dict(r,prediction_seal={'path':str(seal_path.resolve()),'sha256':digest(seal_path)})







