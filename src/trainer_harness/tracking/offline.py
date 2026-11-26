"""SwanLab offline projection of authoritative SQLite events.

Store contract: connection is an autocommit sqlite3 connection, events has
(event_id TEXT, event_json TEXT), and append_event durably commits an event and
returns a dict containing its event_id. See the component verification fixture.
Projection uses replaceable snapshots because SwanLab offline cannot resume runs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _time():
    return datetime.now(timezone.utc).isoformat()


def _hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _key(event):
    # Identity is explicit; evaluation and keep need no fabricated candidate.
    return _hash(_json([event.get('task_id'), event.get('episode_id'),
                        event.get('candidate_id'), event.get('attempt_id'),
                        event.get('job_type', 'episode')]))[:24]


def _safe_error(exc):
    # Exception messages and SDK output may contain credentials or paths.
    return type(exc).__name__


class OfflineTracker:
    def __init__(self, root: str, store, *, run_id=None, episode_id=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.db = store.connection
        self.run_id, self.episode_id = run_id, episode_id
        if (run_id is None) != (episode_id is None):
            raise ValueError('both trusted run and episode required')
        if episode_id is not None:
            row = self.db.execute('SELECT run_id,task_id FROM episodes WHERE episode_id=?', (episode_id,)).fetchone()
            if not row or row[0] != run_id:
                raise ValueError('tracker run/episode identity mismatch')
            self.task_id = row[1]
        if self.db.in_transaction:
            raise ValueError('tracker requires a committed store connection')
        self.db.execute('''CREATE TABLE IF NOT EXISTS tracking_projection (
            event_id TEXT PRIMARY KEY, experiment_key TEXT NOT NULL,
            projection_status TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0,
            logdir TEXT, error_code TEXT, projected_at TEXT)''')
        self._discover()

    def _events(self):
        if self.episode_id is None:
            rows = self.db.execute('SELECT event_id,event_json FROM events ORDER BY rowid').fetchall()
        else:
            # Resolve lifecycle, budget, decision and ACK identities in SQL before
            # decoding/history verification; old shared episodes never get replayed.
            reservation_query = ('SELECT reservation_id FROM reservations WHERE episode_id=?'
                if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='reservations'").fetchone() else 'SELECT NULL WHERE ? IS NULL')
            rows = self.db.execute("""SELECT event_id,event_json FROM events WHERE
                (json_extract(event_json,'$.episode_id') IS NULL OR json_extract(event_json,'$.episode_id')=?) AND (
                json_extract(event_json,'$.episode_id')=? OR json_extract(event_json,'$.run_id')=? OR
                json_extract(event_json,'$.identity') IN (?,?) OR json_extract(event_json,'$.identity[0]')=? OR
                json_extract(event_json,'$.reservation_id') IN (""" + reservation_query + """) OR
                json_extract(event_json,'$.identity') IN (SELECT submission_id FROM outbox WHERE episode_id=?)) ORDER BY rowid""",
                (self.episode_id,self.episode_id,self.run_id,self.run_id,self.episode_id,self.episode_id,self.episode_id,self.episode_id)).fetchall()
        for event_id, raw in rows:
            event = json.loads(raw)
            if event.get('event_id') != event_id:
                raise ValueError('event identity mismatch in authoritative store')
            if self.episode_id is not None:
                event = dict(event, source_event_id=event_id, run_id=self.run_id, episode_id=self.episode_id, task_id=event.get('task_id') or self.task_id,
                    event_id=self._projection_id(event_id), projection_scope='current-episode-v1')
                event_id = event['event_id']
            if event.get('type') != 'integration_executor_lifecycle':
                yield event
                continue
            payload = event.get('payload')
            if not isinstance(payload, dict) or payload.get('type') not in ('start', 'heartbeat', 'end', 'failure'):
                raise ValueError('invalid executor lifecycle wrapper')
            # The journal retains the original wrapper; only this projection
            # view is unwrapped and keyed by the real candidate/attempt.
            projected = dict(event, event_type=payload['type'], task_id=payload.get('task_id'),
                             candidate_id=payload.get('candidate_id'), attempt_id=payload.get('attempt_id'),
                             job_type='industrial_train' if event.get('operation_id') == 'train' else 'evaluation')
            yield projected
            history = payload.get('history')
            if payload['type'] != 'end' or event.get('operation_id') != 'train' or not isinstance(history, dict):
                continue
            records, expected = history.get('records'), history.get('sha256')
            if history.get('status') != 'imported_after_completion' or not isinstance(records, list) or not isinstance(expected, str):
                raise ValueError('unverified imported epoch history')
            source = Path(history['path'])
            if not source.is_file():
                rounds_dir = next((p for p in source.parents if p.name == 'rounds'), None)
                roots = [self.root.parent / 'published']
                if rounds_dir is not None:
                    roots.append(rounds_dir.parent / 'published')
                matches = sorted({p.resolve() for root in roots for p in root.glob('*/history.jsonl')
                                  if hashlib.sha256(p.read_bytes()).hexdigest() == expected})
                if len(matches) != 1:
                    raise ValueError('published history source not uniquely resolved')
                source = matches[0]
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected or [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()] != records:
                raise ValueError('imported history bytes or records do not match')
            for index, record in enumerate(records):
                values = {k:record[k] for k in ('epoch','step','loss') if k in record}
                validation = record.get('validation')
                if isinstance(validation, dict):
                    values.update({k:validation[k] for k in ('accuracy','rmse','mae') if k in validation})
                if set(('epoch','step','loss')) - set(values):
                    raise ValueError('history lacks epoch or loss')
                yield {'event_id': event_id + ':wp06-epoch-v1:' + str(index), 'event_type':'epoch_history',
                       'type':'epoch_history', 'episode_id':event.get('episode_id'), 'task_id':payload.get('task_id'),
                       'candidate_id':payload.get('candidate_id'), 'attempt_id':payload.get('attempt_id'),
                       'job_type':'industrial_train', 'payload':values,
                       'source_event_id':event_id, 'source_history_sha256':expected,
                       'projection_version':'wp06-imported-history-v1', 'timing':'imported_after_finish'}

    def _projection_id(self, event_id):
        return event_id if self.episode_id is None else event_id + ':episode-scope-v1:' + _hash(self.episode_id)[:16]

    def _scope_rows(self, key=None):
        query = 'SELECT event_id,experiment_key,projection_status,generation,logdir,error_code,projected_at FROM tracking_projection'
        args = ()
        if self.episode_id is not None:
            ids = [e['event_id'] for e in self._events()]
            if not ids: return []
            query += ' WHERE event_id IN (' + ','.join('?' for _ in ids) + ')'
            args = tuple(ids)
        rows = self.db.execute(query + ' ORDER BY event_id', args).fetchall()
        return [row for row in rows if key is None or row[1] == key]

    def _update(self, key, assignment, values):
        # Update exact owned projection rows, never a shared historical key.
        ids = [row[0] for row in self._scope_rows(key)]
        self.db.executemany('UPDATE tracking_projection SET ' + assignment + ' WHERE event_id=?',
            [tuple(values) + (event_id,) for event_id in ids])

    def _discover(self):
        # Also repairs a crash between authoritative commit and projection indexing.
        for event in self._events():
            self.db.execute('INSERT OR IGNORE INTO tracking_projection '
                            '(event_id, experiment_key, projection_status) VALUES (?, ?, ?)',
                            (event['event_id'], _key(event), 'pending'))

    def record(self, event: dict) -> dict:
        if not isinstance(event, dict):
            raise TypeError('event must be a dict')
        event = json.loads(_json(event))
        kind = event.get('event_type', event.get('type'))
        if kind in ('start', 'heartbeat', 'end', 'failure'):
            stamp = event.get('timestamp', event.get('occurred_at'))
            try:
                parsed = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
                if parsed.tzinfo is None:
                    raise ValueError('timestamp requires timezone')
            except (AttributeError, ValueError):
                raise ValueError('lifecycle event requires actual timezone-aware timestamp') from None
        if self.db.in_transaction:
            raise ValueError('record must run after the business transaction commits')
        # Store must assign/validate stable identities and commit before projection.
        persisted = self.store.append_event(event)
        if self.db.in_transaction:
            raise RuntimeError('store did not commit the event before projection')
        event_id = persisted.get('event_id')
        if not isinstance(event_id, str) or not event_id:
            raise ValueError('store did not return an event_id')
        self._discover()
        row = self.db.execute('SELECT experiment_key FROM tracking_projection WHERE event_id=?', (self._projection_id(event_id),)).fetchone()
        if row is None:
            raise RuntimeError('committed event not found in store')
        return self._project(row[0])

    def _project(self, key):
        events = [e for e in self._events() if _key(e) == key]
        generation = max([row[3] for row in self._scope_rows(key)] or [0]) + 1
        if not events: raise ValueError('projection key outside tracker scope')
        logdir = str(self.root / 'experiments' / key / ('generation-%04d' % generation))
        Path(logdir).mkdir(parents=True, exist_ok=True)
        # Only event types, timestamps and allowlisted numeric metrics reach SwanLab.
        # The raw event contents stay in the authoritative database.
        series = []
        finished = False
        for e in events:
            kind = str(e.get('event_type', e.get('type', 'unknown')))
            payload = e.get('payload') if isinstance(e.get('payload'), dict) else {}
            if kind in ('end', 'failure'):
                finished = True
            if kind in ('epoch_history', 'epoch') and not finished:
                self._update(key, "projection_status='failed', error_code=?", ('history_before_finish',))
                return {'schema_version': 1, 'status': 'failed', 'experiment_key': key, 'error': 'history_before_finish', 'authoritative_event_saved': True}
            item = {'kind': kind, 'timestamp': e.get('timestamp', e.get('occurred_at'))}
            if kind in ('epoch_history', 'epoch'):
                item['metrics'] = {k: v for k, v in payload.items() if k in ('epoch', 'step', 'loss', 'train_loss', 'val_loss', 'accuracy', 'rmse', 'mae') and isinstance(v, (int, float)) and not isinstance(v, bool)}
            series.append(item)
        first = events[0]
        group = _hash(_json([first.get('task_id'), first.get('episode_id')]))[:24]
        job = first.get('job_type')
        if job not in ('industrial_train', 'evaluation', 'episode', 'development'):
            job = 'episode'
        request = {'logdir': logdir, 'key': key, 'group': group, 'job_type': job, 'generation': generation, 'synthetic_fixture': all(e.get('fixture') == 'synthetic' for e in events), 'series': series}
        env = {k: v for k, v in os.environ.items() if k.upper() in ('SYSTEMROOT', 'WINDIR', 'PATH', 'PATHEXT', 'COMSPEC', 'PYTHONPATH')}
        env.update({'SWANLAB_MODE': 'offline', 'SWANLAB_SAVE_DIR': str(self.root / 'sdk-home'),
                    'SWANLAB_DISABLE_GIT': 'true', 'TEMP': str(self.root), 'TMP': str(self.root), 'USERPROFILE': str(self.root), 'HOME': str(self.root), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        try:
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('_swan_worker.py'))],
                                    input=_json(request), text=True, encoding='utf-8',
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, errors='replace', env=env, timeout=120)
            if result.returncode:
                raise RuntimeError('offline worker failed')
            output = json.loads(result.stdout.splitlines()[-1])
            if output.get('status') != 'ok':
                raise RuntimeError('offline worker did not confirm completion')
            self._update(key, "projection_status='projected', generation=?, logdir=?, error_code=NULL, projected_at=?", (generation, logdir, _time()))
            return {'schema_version': 1, 'status': 'projected', 'experiment_key': key, 'generation': generation, 'logdir': logdir, 'authoritative_event_saved': True, 'sync': 'offline_only'}
        except Exception as exc:
            self._update(key, "projection_status='failed', generation=?, logdir=?, error_code=?", (generation, logdir, _safe_error(exc)))
            return {'schema_version': 1, 'status': 'failed', 'experiment_key': key, 'generation': generation, 'error': _safe_error(exc), 'authoritative_event_saved': True}

    def finish(self) -> dict:
        self._discover()
        keys = sorted({row[1] for row in self._scope_rows() if row[2] != 'projected'})
        retries = [self._project(key) for key in keys]
        mapping = [{'event_id': r[0], 'experiment_key': r[1], 'status': r[2], 'generation': r[3], 'logdir': r[4], 'error': r[5], 'projected_at': r[6]} for r in self._scope_rows()]
        export = {'schema_version': 1, 'mapping': mapping, 'sync': 'offline_only', 'public_judge_link': None, 'public_judge_link_reason': 'deferred; no cloud access in this stage'}
        target = self.root / 'event-map.json'
        target.write_text(_json(export) + '\n', encoding='utf-8')
        return {'schema_version': 1, 'status': 'failed' if any(m['status'] != 'projected' for m in mapping) else 'projected', 'mapping_path': str(target), 'mapping_sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'retries': retries, 'sync': 'offline_only', 'public_judge_link': None, 'public_judge_link_reason': export['public_judge_link_reason']}


def export_contest_iterations(records: list[dict], output_dir: str | Path, *, task_id: str | None = None, project: str = 'v12-contest-offline') -> dict:
    """Export V12 contest round/iteration records into offline SwanLab-compatible artifacts."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    events_path = root / 'contest-iterations-events.jsonl'
    sanitized_rows = []
    for idx, rec in enumerate(records, 1):
        if not isinstance(rec, dict):
            continue
        pm = rec.get('parent_metrics') or {}
        cm = rec.get('candidate_metrics') or {}
        row = {
            'step': int(rec.get('round', idx)),
            'task_id': task_id or rec.get('task_id'),
            'candidate_id': rec.get('candidate_id'),
            'race_candidate_id': rec.get('race_candidate_id'),
            'family': rec.get('family'),
            'selected': rec.get('selected_artifact_id') == rec.get('candidate_id'),
            'gate_reason': rec.get('gate_reason'),
            'host_primary_metric': rec.get('host_primary_metric'),
            'parent_metrics': {k: v for k, v in pm.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            'candidate_metrics': {k: v for k, v in cm.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            'cost': rec.get('cost') or {},
        }
        sanitized_rows.append(row)
    events_path.write_text(''.join(_json(r) + '\n' for r in sanitized_rows), encoding='utf-8')

    swan_logdir = None
    swan_status = 'jsonl_only'
    try:
        import socket
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_conn = socket.create_connection

        def _blocked(*args, **kwargs):
            raise OSError('network disabled for offline export')

        socket.socket.connect = _blocked
        socket.socket.connect_ex = _blocked
        socket.create_connection = _blocked
        try:
            import swanlab
            swan_dir = root / 'swanlab-offline'
            swan_dir.mkdir(parents=True, exist_ok=True)
            exp_name = f"{task_id or 'contest'}-v12"
            swanlab.init(
                project=project,
                experiment_name=exp_name,
                mode='offline',
                logdir=str(swan_dir),
                config={'task_id': task_id, 'schema_version': 2, 'sync': 'offline_only'},
            )
            for row in sanitized_rows:
                payload = {'selected': 1 if row['selected'] else 0}
                for prefix, src in (('parent', row['parent_metrics']), ('candidate', row['candidate_metrics'])):
                    for k, v in src.items():
                        payload[f'{prefix}/{k}'] = v
                if isinstance(row.get('host_primary_metric'), (int, float)):
                    payload['host/primary_metric'] = row['host_primary_metric']
                swanlab.log(payload, step=row['step'])
            swanlab.finish()
            swan_logdir = str(swan_dir)
            swan_status = 'projected'
        finally:
            socket.socket.connect = orig_connect
            socket.socket.connect_ex = orig_connect_ex
            socket.create_connection = orig_create_conn
    except Exception:
        swan_status = 'jsonl_only'

    summary = {
        'schema_version': 1,
        'sync': 'offline_only',
        'status': swan_status,
        'task_id': task_id,
        'records_exported': len(sanitized_rows),
        'events_path': str(events_path),
        'events_sha256': hashlib.sha256(events_path.read_bytes()).hexdigest(),
        'swanlab_logdir': swan_logdir,
        'exported_at': _time(),
    }
    manifest_path = root / 'contest-swan-export.json'
    manifest_path.write_text(_json(summary) + '\n', encoding='utf-8')
    return summary



