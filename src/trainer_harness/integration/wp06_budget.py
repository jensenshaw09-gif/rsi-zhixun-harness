"""RunStore-backed admission and settlement for one external model call."""
import json
import math
from trainer_harness.runtime._common import canonical, digest, stable_id

DIMENSIONS = ('calls','input_tokens','output_tokens','tokens','wall_seconds')

class ModelBudget:
    def __init__(self, store, run_id, limits):
        if set(limits) != {'run','episode','round'} or any(set(scope) != set(DIMENSIONS) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in scope.values()) for scope in limits.values()):
            raise ValueError('model budget needs positive finite limits at run, episode and round scopes')
        self.store, self.run_id, self.limits = store, run_id, dict(limits)
        with store.transaction():
            store.connection.execute('CREATE TABLE IF NOT EXISTS wp06_model_budget_config (run_id TEXT PRIMARY KEY, limits_json TEXT NOT NULL, limits_sha256 TEXT NOT NULL)')
            store.connection.execute('CREATE TABLE IF NOT EXISTS wp06_model_reservations (reservation_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, episode_id TEXT NOT NULL, round_id INTEGER NOT NULL, estimate_json TEXT NOT NULL, actual_json TEXT, unknown_json TEXT, status TEXT NOT NULL)')
            row=store.connection.execute('SELECT limits_json FROM wp06_model_budget_config WHERE run_id=?',(run_id,)).fetchone()
            if row and row[0] != canonical(limits): raise ValueError('model limits changed within run')
            if not row: store.connection.execute('INSERT INTO wp06_model_budget_config VALUES (?,?,?)',(run_id,canonical(limits),digest(limits)))

    def remaining(self, episode, round_id):
        available=[]
        rows=self.store.connection.execute('SELECT episode_id,round_id,estimate_json,actual_json,unknown_json,status FROM wp06_model_reservations WHERE run_id=?',(self.run_id,)).fetchall()
        for scope in ('run','episode','round'):
            used={d:0 for d in DIMENSIONS}
            for ep,rnd,estimate,actual,unknown,status in rows:
                if scope != 'run' and ep != episode: continue
                if scope == 'round' and rnd != round_id: continue
                if status in ('unknown','exceeded'): raise ValueError('unreconciled or exceeded model cost blocks next call')
                amounts=json.loads(estimate if status == 'reserved' else actual)
                for d in DIMENSIONS: used[d]+=amounts[d]
            available.append({d:self.limits[scope][d]-used[d] for d in DIMENSIONS})
        return {d:min(item[d] for item in available) for d in DIMENSIONS}

    def reserve(self, episode, round_id, input_tokens, max_output, wall_seconds, evidence):
        if type(input_tokens) is not int or input_tokens < 1 or type(max_output) is not int or max_output < 1 or type(wall_seconds) not in (int,float) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ValueError('invalid measured preflight')
        amounts={'calls':1,'input_tokens':input_tokens,'output_tokens':max_output,'tokens':input_tokens+max_output,'wall_seconds':wall_seconds}
        rid=stable_id('wp06-model-reservation',[self.run_id,episode,round_id])
        with self.store.transaction():
            if self.store.connection.execute('SELECT 1 FROM wp06_model_reservations WHERE reservation_id=?',(rid,)).fetchone():
                raise ValueError('model request already reserved; no retry')
            remaining=self.remaining(episode,round_id)
            if any(amounts[d]>remaining[d] for d in DIMENSIONS): raise ValueError('model budget admission rejected')
            self.store.connection.execute('INSERT INTO wp06_model_reservations VALUES (?,?,?,?,?,?,?,?)',(rid,self.run_id,episode,round_id,canonical(amounts),None,None,'reserved'))
            self.store.append_event({'event_id':'budget-reserve-'+rid,'type':'wp06_model_budget_reserve','run_id':self.run_id,'episode_id':episode,'round_id':round_id,'reservation_id':rid,'estimate':amounts,'preflight':evidence})
        return rid

    def settle(self, rid, usage, wall_seconds, generation_started):
        with self.store.transaction():
            row=self.store.connection.execute('SELECT estimate_json,status FROM wp06_model_reservations WHERE reservation_id=?',(rid,)).fetchone()
            if not row or row[1]!='reserved': raise ValueError('model reservation not active')
            unknown={}
            def token(k):
                v=usage.get(k) if isinstance(usage,dict) else None
                if type(v) is not int or v < 0: unknown[k]={'reason':'service did not confirm usage','upper_bound':None}; return None
                return v
            inp=token('prompt_tokens');out=token('completion_tokens')
            if type(wall_seconds) not in (int,float) or not math.isfinite(wall_seconds) or wall_seconds < 0:
                unknown['wall_seconds']={'reason':'wall time unavailable','upper_bound':None};wall_seconds=None
            if not generation_started: unknown['calls']={'reason':'generation status ambiguous','upper_bound':None}
            if inp is None or out is None: unknown['tokens']={'reason':'token usage incomplete','upper_bound':None}
            actual={'calls':1,'input_tokens':inp,'output_tokens':out,'tokens':inp+out if inp is not None and out is not None else None,'wall_seconds':wall_seconds}
            estimate=json.loads(row[0]);exceeded=any(v is not None and v>estimate[d] for d,v in actual.items())
            status='exceeded' if exceeded else 'unknown' if unknown else 'settled'
            self.store.connection.execute('UPDATE wp06_model_reservations SET actual_json=?,unknown_json=?,status=? WHERE reservation_id=?',(canonical(actual),canonical(unknown),status,rid))
            self.store.append_event({'event_id':'budget-settle-'+rid,'type':'wp06_model_budget_settle','reservation_id':rid,'actual':actual,'unknown':unknown,'status':status,'external_gpu_cpu_cost':{'value':None,'reason':'cloud service does not provide device resource usage'}})
        return status
