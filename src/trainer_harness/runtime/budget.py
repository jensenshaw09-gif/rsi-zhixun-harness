"""Persistent, conservative resource reservations over the authoritative RunStore.

See reports/inner/runtime/budget/README.md for input and execution contracts.
"""
import json
import math
import uuid
from datetime import datetime, timezone

from ._common import canonical, digest

DIMENSIONS = ('wall_seconds', 'cpu_seconds', 'memory_bytes', 'disk_bytes',
              'steps', 'calls', 'retries', 'tokens', 'input_tokens', 'output_tokens')


def memory_accounting_mode(limits):
    """Versioned opt-in; absent keys retain cumulative historical accounting."""
    mode = limits.get('memory_accounting', 'cumulative-v1')
    if mode not in ('cumulative-v1', 'capacity-v1'):
        raise ValueError('invalid memory_accounting mode')
    return mode


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('deadline must have a UTC offset')
    return result.astimezone(timezone.utc)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _amounts(value):
    if not isinstance(value, dict):
        raise ValueError('resource amounts must be a dict')
    if any(k not in DIMENSIONS or not _number(v) for k, v in value.items()):
        raise ValueError('invalid resource amount or dimension')
    return value


class BudgetLedger:
    def __init__(self, store, limits: dict):
        if not isinstance(limits, dict):
            raise ValueError('limits must be a dict')
        self.store, self.limits = store, json.loads(canonical(limits))
        limits = self.limits
        memory_accounting_mode(limits)
        for scope in ('run', 'episode', 'round'):
            _amounts(limits.get(scope, {}))
        if limits.get('deadline_utc') is not None:
            _utc(limits['deadline_utc'])
        # DDL uses individual statements so it never commits an outer transaction.
        with store.transaction():
            store.connection.execute('''CREATE TABLE IF NOT EXISTS budget_configs(
                run_id TEXT PRIMARY KEY REFERENCES runs(run_id), config_json TEXT NOT NULL,
                config_sha256 TEXT NOT NULL)''')
            store.connection.execute('''CREATE TABLE IF NOT EXISTS reservations(
                reservation_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
                episode_id TEXT NOT NULL, round_id INTEGER NOT NULL, estimate_json TEXT NOT NULL,
                actual_json TEXT, unknown_json TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL,
                settled_at TEXT, FOREIGN KEY(episode_id,round_id) REFERENCES rounds(episode_id,round_id))''')

    def _bind(self, run_id, episode_id, round_id):
        row = self.store.connection.execute('SELECT run_id FROM episodes WHERE episode_id=?', (episode_id,)).fetchone()
        if not row or row[0] != run_id or not self.store.connection.execute(
                'SELECT 1 FROM rounds WHERE episode_id=? AND round_id=?', (episode_id, round_id)).fetchone():
            raise ValueError('run/episode/round identity mismatch')
        encoded = canonical(self.limits)
        row = self.store.connection.execute('SELECT config_json FROM budget_configs WHERE run_id=?', (run_id,)).fetchone()
        if row and row[0] != encoded:
            raise ValueError('budget configuration changed within run')
        if not row:
            self.store.connection.execute('INSERT INTO budget_configs VALUES (?,?,?)', (run_id, encoded, digest(self.limits)))

    def _remaining(self, run_id, episode_id, round_id):
        rows = self.store.connection.execute('SELECT episode_id,round_id,estimate_json,actual_json,unknown_json,status FROM reservations WHERE run_id=?', (run_id,)).fetchall()
        output = {}
        for scope, caps in ((s, self.limits.get(s, {})) for s in ('run', 'episode', 'round')):
            used = {d: 0 for d in caps}; reserved = {d: 0 for d in caps}; unknown = set()
            for ep, rnd, est_s, act_s, unk_s, status in rows:
                if scope != 'run' and ep != episode_id: continue
                if scope == 'round' and rnd != round_id: continue
                est = json.loads(est_s); actual = json.loads(act_s) if act_s else {}
                pending = json.loads(unk_s) if unk_s else {}
                for d in caps:
                    # Settled RSS peaks remain immutable history, but physical
                    # capacity is reusable once the reservation has completed.
                    # Outstanding estimates and unknown bounds below still hold
                    # capacity, including reservations retained by a fuse.
                    if (d != 'memory_bytes' or memory_accounting_mode(self.limits) != 'capacity-v1'
                            or d in pending):
                        used[d] += actual.get('amounts', {}).get(d, 0)
                    if status in ('reserved', 'fused'): reserved[d] += est['amounts'].get(d, 0)
                    elif d in pending:
                        bound = pending[d].get('upper_bound')
                        if bound is None: unknown.add(d)
                        else: reserved[d] += bound
            avail = {d: None if d in unknown else max(0, caps[d] - used[d] - reserved[d]) for d in caps}
            output[scope] = {'limits': caps, 'used': used, 'reserved': reserved, 'available': avail,
                             'unknown_dimensions': sorted(unknown)}
        available = {}
        for d in DIMENSIONS:
            values = [output[s]['available'][d] for s in output if d in output[s]['available']]
            if values: available[d] = None if None in values else min(values)
        deadline = self.limits.get('deadline_utc')
        if deadline is not None:
            # The absolute clock already reflects settled elapsed time. Charge only
            # outstanding reservations and additional pending costs here, once per
            # run, including when no explicit scope has a wall_seconds limit.
            outstanding = 0
            unbounded = False
            for _, _, est_s, _, unk_s, status in rows:
                if status in ('reserved', 'fused'):
                    outstanding += json.loads(est_s)['amounts'].get('wall_seconds', 0)
                elif unk_s and 'wall_seconds' in (pending := json.loads(unk_s)):
                    bound = pending['wall_seconds'].get('upper_bound')
                    if bound is None:
                        unbounded = True
                    else:
                        outstanding += bound
            time_left = None if unbounded else max(0.0, (_utc(deadline) - _now()).total_seconds() - outstanding)
            scoped = available.get('wall_seconds', time_left)
            available['wall_seconds'] = None if time_left is None or scoped is None else min(scoped, time_left)
        return {'schema_version': 1, 'scopes': output, 'available': available, 'deadline_utc': deadline}

    def remaining(self, run_id, episode_id, round_id):
        with self.store.transaction():
            self._bind(run_id, episode_id, round_id)
            return self._remaining(run_id, episode_id, round_id)

    def reserve(self, run_id, episode_id, round_id, estimate: dict):
        # Missing measurements or any configured dimension is a rejection, not a free cost.
        with self.store.transaction():
            self._bind(run_id, episode_id, round_id)
            try:
                if not isinstance(estimate, dict) or not isinstance(estimate.get('measurement_refs'), list) or not estimate['measurement_refs'] or any(not isinstance(x, str) or not x.strip() for x in estimate['measurement_refs']):
                    raise ValueError('measurement_refs required')
                factor = estimate.get('safety_factor')
                if not _number(factor) or factor < 1.2:
                    raise ValueError('safety_factor must be at least 1.2')
                phases = [_amounts(estimate.get(p)) for p in ('train_upper', 'evaluation_upper', 'reserve_finalize')]
                required = set().union(*(set(self.limits.get(s, {})) for s in ('run', 'episode', 'round')))
                if self.limits.get('deadline_utc'): required.add('wall_seconds')
                if not required or any(any(d not in phase for d in required) for phase in phases):
                    raise ValueError('all phases require bounds for every limited dimension')
                # Supplied phase bounds are measured upper bounds before the safety factor.
                amounts = {d: sum(phase[d] for phase in phases) * factor for d in required}
                if any(not _number(x) for x in amounts.values()): raise ValueError('invalid total')
            except (TypeError, ValueError) as exc:
                return {'schema_version': 1, 'reservation_id': None, 'status': 'keep_current', 'reason': 'invalid_estimate', 'detail': str(exc)}
            reservation_id = estimate.get('reservation_id') or 'reservation-' + uuid.uuid4().hex
            if not isinstance(reservation_id, str) or not reservation_id: raise ValueError('invalid reservation_id')
            body = dict(estimate, amounts=amounts)
            old = self.store.connection.execute('SELECT run_id,episode_id,round_id,estimate_json,status FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
            if old:
                if old[:4] != (run_id, episode_id, round_id, canonical(body)): raise ValueError('reservation identity conflict')
                return {'schema_version': 1, 'reservation_id': reservation_id, 'status': old[4], 'amounts': amounts}
            available = self._remaining(run_id, episode_id, round_id)['available']
            if any(available.get(d) is None or amounts[d] > available[d] for d in required):
                return {'schema_version': 1, 'reservation_id': None, 'status': 'keep_current', 'reason': 'insufficient_budget', 'required': amounts, 'available': available}
            self.store.connection.execute('INSERT INTO reservations VALUES (?,?,?,?,?,?,?,?,?,?)',
                (reservation_id, run_id, episode_id, round_id, canonical(body), None, None, 'reserved', _now().isoformat(), None))
            self.store.append_event({'event_id': 'budget-reserve-' + reservation_id, 'type': 'budget_reserve', 'reservation_id': reservation_id, 'run_id': run_id, 'episode_id': episode_id, 'round_id': round_id, 'estimate': body})
            return {'schema_version': 1, 'reservation_id': reservation_id, 'status': 'reserved', 'amounts': amounts}

    def check_execution(self, reservation_id, observed: dict, phase='train_upper'):
        """Caller must terminate the active candidate immediately when fuse=True.

        observed contains cumulative measurements for the named phase; polling must
        include each limited dimension that the caller can measure while running.
        """
        _amounts(observed)
        if phase not in ('train_upper', 'evaluation_upper', 'reserve_finalize'):
            raise ValueError('invalid phase')
        with self.store.transaction():
            row = self.store.connection.execute('SELECT estimate_json,status FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
            if not row or row[1] not in ('reserved', 'fused'): raise ValueError('reservation is not active')
            estimate = json.loads(row[0]); bounds = estimate[phase]; factor = estimate['safety_factor']
            broken = sorted(d for d, v in observed.items() if d not in bounds or v > bounds[d] * factor)
            deadline = self.limits.get('deadline_utc')
            if deadline and _now() >= _utc(deadline): broken.append('deadline_utc')
            if broken and row[1] == 'reserved':
                self.store.connection.execute("UPDATE reservations SET status='fused' WHERE reservation_id=?", (reservation_id,))
                self.store.append_event({'event_id':'budget-fuse-' + reservation_id, 'type':'budget_fuse', 'reservation_id':reservation_id, 'phase':phase, 'observed':observed, 'broken_dimensions':broken})
            fused = bool(broken) or row[1] == 'fused'
            return {'schema_version': 1, 'fuse': fused, 'decision': 'keep_current' if fused else 'continue', 'broken_dimensions': broken}

    def prepare_settlement(self, reservation_id, actual: dict, unknown: dict | None = None):
        """Persist measured pre-publication cost while retaining the tail reserve.

        This is not settlement or permission to spend the reserve.  A later
        ``settle`` must include measured publication, acknowledgement and
        tracking costs.  A crash before that settlement leaves the reservation
        active, so another round cannot consume its budget by accident.
        """
        if not isinstance(actual, dict) or not isinstance(actual.get('amounts'), dict):
            raise ValueError('actual.amounts required')
        amounts = _amounts(actual['amounts'])
        unknown = {} if unknown is None else unknown
        if not isinstance(unknown, dict):
            raise ValueError('unknown must be a dict')
        if not isinstance(actual.get('measurement_coverage'), dict) or not isinstance(actual.get('raw_units'), dict):
            raise ValueError('measurement coverage and units required')
        with self.store.transaction():
            row = self.store.connection.execute(
                'SELECT estimate_json,status FROM reservations WHERE reservation_id=?',
                (reservation_id,)).fetchone()
            if not row or row[1] not in ('reserved', 'fused'):
                raise ValueError('active reservation required')
            estimate = json.loads(row[0])
            required = set(estimate['amounts'])
            if required - set(amounts) - set(unknown):
                raise ValueError('unmeasured dimensions must be unknown')
            if (set(amounts) | set(unknown)) - set(actual['measurement_coverage']) or (set(amounts) | set(unknown)) - set(actual['raw_units']):
                raise ValueError('coverage and units required')
            factor = estimate['safety_factor']
            available = {d: estimate['amounts'][d] - estimate['reserve_finalize'][d] * factor
                         for d in required}
            exceeded = row[1] == 'fused' or any(amounts.get(d, 0) > available[d] for d in required)
            event = {'event_id': 'budget-preliminary-' + reservation_id,
                     'type': 'budget_preliminary', 'reservation_id': reservation_id,
                     'actual': actual, 'unknown': unknown, 'tail_reserved': {
                         d: estimate['reserve_finalize'][d] * factor for d in required},
                     'adoption_allowed': not exceeded and not unknown,
                     'exceeded': exceeded}
            self.store.append_event(event)
            return event

    def settle(self, reservation_id, actual: dict, unknown: dict | None = None):
        if not isinstance(actual, dict) or not isinstance(actual.get('amounts'), dict): raise ValueError('actual.amounts required')
        _amounts(actual['amounts']); canonical(actual)
        if not isinstance(actual.get('measurement_coverage'), dict) or not isinstance(actual.get('raw_units'), dict):
            raise ValueError('measurement_coverage and raw_units required')
        unknown = {} if unknown is None else unknown
        if not isinstance(unknown, dict): raise ValueError('unknown must be a dict')
        for d, info in unknown.items():
            if d not in DIMENSIONS or not isinstance(info, dict) or not isinstance(info.get('reason'), str) or not info['reason'] or (info.get('upper_bound') is not None and (not _number(info['upper_bound']) or info['upper_bound'] == 0)):
                raise ValueError('unknown cost needs reason and optional upper_bound')
        canonical(unknown)
        if (set(actual['amounts']) | set(unknown)) - set(actual['measurement_coverage']) or (set(actual['amounts']) | set(unknown)) - set(actual['raw_units']):
            raise ValueError('coverage and raw units required for every reported dimension')
        with self.store.transaction():
            row = self.store.connection.execute('SELECT estimate_json,actual_json,unknown_json,status FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
            if not row: raise ValueError('unknown reservation')
            if row[3] not in ('reserved', 'fused'):
                if row[1] == canonical(actual) and row[2] == canonical(unknown):
                    exceeded = row[3] in ('settled_exceeded', 'pending_unknown_exceeded')
                    return {'schema_version': 1, 'reservation_id': reservation_id, 'status': row[3], 'fuse': exceeded, 'decision': 'keep_current' if exceeded else None}
                raise ValueError('settlement identity conflict')
            required = set(json.loads(row[0])['amounts'])
            if required - set(actual['amounts']) - set(unknown): raise ValueError('unmeasured dimensions must be unknown')
            bounds = json.loads(row[0])['amounts']
            exceeded = row[3] == 'fused' or any(d in bounds and value > bounds[d] for d, value in actual['amounts'].items())
            status = ('pending_unknown_exceeded' if exceeded else 'pending_unknown_cost') if unknown else ('settled_exceeded' if exceeded else 'settled')
            self.store.connection.execute('UPDATE reservations SET actual_json=?,unknown_json=?,status=?,settled_at=? WHERE reservation_id=?', (canonical(actual), canonical(unknown), status, _now().isoformat(), reservation_id))
            self.store.append_event({'event_id':'budget-settle-' + reservation_id, 'type':'budget_settle', 'reservation_id':reservation_id, 'actual':actual, 'unknown':unknown, 'status':status, 'fuse':exceeded})
            return {'schema_version': 1, 'reservation_id': reservation_id, 'status': status, 'fuse': exceeded, 'decision': 'keep_current' if exceeded else None}
