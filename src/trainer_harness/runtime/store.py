"""Durable runtime state and derivative event export."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from ._common import canonical, digest, stable_id
from .artifacts import validate

_STATES = ('observed', 'planned', 'running', 'evaluated', 'decided', 'submitted')


def _validate_checkpoint(path, manifest, artifact, checkpoint=None):
    """Bind the actual checkpoint path, not just its digest, to the publication."""
    root = Path(path).resolve(strict=True)
    proposed = artifact.get('checkpoint_path')
    if not isinstance(proposed, str) or not proposed:
        raise ValueError('published checkpoint_path required')
    selected = Path(proposed).resolve(strict=True)
    matches = [item for item in manifest['files']
               if (root / item['path']).resolve(strict=True) == selected]
    if len(matches) != 1 or matches[0]['sha256'] != artifact.get('checkpoint_sha256'):
        raise ValueError('checkpoint path and hash must identify a published file')
    if checkpoint is not None:
        ack_path = checkpoint.get('path') if isinstance(checkpoint, dict) else None
        if (not isinstance(ack_path, str) or not ack_path
                or Path(ack_path).resolve(strict=True) != selected
                or checkpoint.get('sha256') != matches[0]['sha256']):
            raise ValueError('ack checkpoint must match published path and hash')


class RunStore:
    def __init__(self, path: str):
        self.path = str(path)
        self.connection = sqlite3.connect(self.path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        c = self.connection
        c.execute('PRAGMA journal_mode=DELETE')
        c.execute('PRAGMA synchronous=EXTRA')
        c.execute('PRAGMA foreign_keys=ON')
        if (c.execute('PRAGMA journal_mode').fetchone()[0].lower(), c.execute('PRAGMA synchronous').fetchone()[0], c.execute('PRAGMA foreign_keys').fetchone()[0]) != ('delete', 3, 1):
            c.close()
            raise RuntimeError('required SQLite durability settings unavailable')
        c.executescript('''
        CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, manifest_json TEXT NOT NULL, manifest_sha256 TEXT NOT NULL UNIQUE);
        CREATE TABLE IF NOT EXISTS episodes(episode_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), task_id TEXT NOT NULL, initial_json TEXT NOT NULL, active_json TEXT NOT NULL, UNIQUE(run_id,task_id));
        CREATE TABLE IF NOT EXISTS rounds(episode_id TEXT NOT NULL REFERENCES episodes(episode_id), round_id INTEGER NOT NULL, state TEXT NOT NULL, observation_json TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY(episode_id,round_id));
        CREATE TABLE IF NOT EXISTS datasets(dataset_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts(attempt_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(episode_id), round_id INTEGER NOT NULL, payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL, FOREIGN KEY(episode_id,round_id) REFERENCES rounds(episode_id,round_id));
        CREATE TABLE IF NOT EXISTS artifacts(artifact_id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, manifest_json TEXT NOT NULL, manifest_sha256 TEXT NOT NULL UNIQUE, payload_json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions(decision_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, round_id INTEGER NOT NULL, decision_json TEXT NOT NULL, decision_sha256 TEXT NOT NULL, artifact_id TEXT REFERENCES artifacts(artifact_id), UNIQUE(episode_id,round_id), FOREIGN KEY(episode_id,round_id) REFERENCES rounds(episode_id,round_id));
        CREATE TABLE IF NOT EXISTS outbox(submission_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL, round_id INTEGER NOT NULL, payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL, status TEXT NOT NULL, ack_json TEXT, UNIQUE(episode_id,round_id), FOREIGN KEY(episode_id,round_id) REFERENCES rounds(episode_id,round_id));
        CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY, event_json TEXT NOT NULL, event_sha256 TEXT NOT NULL);
        ''')

    @contextmanager
    def transaction(self):
        if self.connection.in_transaction:
            yield
            return
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.connection.execute('COMMIT')
        except BaseException:
            self.connection.execute('ROLLBACK')
            raise

    def _event(self, kind, identity, payload):
        return self.append_event({'event_id': stable_id('evt', [kind, identity]), 'type': kind, 'identity': identity, 'payload': payload})

    def append_event(self, event: dict) -> dict:
        event = dict(event)
        if 'event_id' not in event:
            event['event_id'] = stable_id('evt', event)
        if not isinstance(event['event_id'], str) or not event['event_id']:
            raise ValueError('invalid event_id')
        encoded = canonical(event)
        with self.transaction():
            old = self.connection.execute('SELECT event_json FROM events WHERE event_id=?', (event['event_id'],)).fetchone()
            if old and old[0] != encoded:
                raise ValueError('event identity conflict')
            if not old:
                self.connection.execute('INSERT INTO events VALUES (?,?,?)', (event['event_id'], encoded, digest(event)))
        return event

    def start_run(self, manifest: dict) -> str:
        if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
            raise ValueError('RunManifest must be a version 1 dict')
        body = dict(manifest)
        claimed = body.pop('manifest_sha256', None)
        sha = digest(body)
        if claimed is not None and claimed != sha:
            raise ValueError('RunManifest hash mismatch')
        run_id = body.get('run_id') or stable_id('run', body)
        with self.transaction():
            row = self.connection.execute('SELECT manifest_json FROM runs WHERE run_id=?', (run_id,)).fetchone()
            if row and row[0] != canonical(body):
                raise ValueError('run identity conflict')
            if not row:
                self.connection.execute('INSERT INTO runs VALUES (?,?,?)', (run_id, canonical(body), sha))
                self._event('run_started', run_id, {'manifest_sha256': sha})
        return run_id

    def start_episode(self, run_id, task_id, initial_checkpoint: dict) -> str:
        if task_id not in ('A', 'B', 'C') or not isinstance(initial_checkpoint, dict) or not initial_checkpoint.get('sha256'):
            raise ValueError('task and initial checkpoint SHA required')
        episode_id = stable_id('episode', [run_id, task_id])
        encoded = canonical(initial_checkpoint)
        with self.transaction():
            row = self.connection.execute('SELECT initial_json FROM episodes WHERE episode_id=?', (episode_id,)).fetchone()
            if row and row[0] != encoded:
                raise ValueError('episode identity conflict')
            if not row:
                self.connection.execute('INSERT INTO episodes VALUES (?,?,?,?,?)', (episode_id, run_id, task_id, encoded, encoded))
                self._event('episode_started', episode_id, {'run_id': run_id, 'task_id': task_id, 'initial_checkpoint': initial_checkpoint})
        return episode_id

    def begin_round(self, episode_id, round_id, observation: dict) -> dict:
        if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
            raise ValueError('invalid round')
        encoded = canonical(observation)
        with self.transaction():
            row = self.connection.execute('SELECT * FROM rounds WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()
            if row:
                if row['observation_json'] != encoded:
                    raise ValueError('round identity conflict')
                return {'episode_id': episode_id, 'round_id': round_id, 'state': row['state']}
            if self.connection.execute('SELECT 1 FROM rounds WHERE episode_id=? AND state != ?', (episode_id,'submitted')).fetchone():
                raise ValueError('previous round not confirmed active')
            last = self.connection.execute('SELECT MAX(round_id) FROM rounds WHERE episode_id=?', (episode_id,)).fetchone()[0]
            if round_id != (last or 0) + 1:
                raise ValueError('rounds must be sequential')
            self.connection.execute('INSERT INTO rounds VALUES (?,?,?,?,?)', (episode_id,round_id,'observed',encoded,encoded))
            self._event('round_observed', [episode_id,round_id], observation)
        return {'episode_id': episode_id, 'round_id': round_id, 'state': 'observed'}

    def transition(self, episode_id, round_id, state: str, payload: dict) -> dict:
        if state not in ('planned', 'running', 'evaluated'):
            raise ValueError('state requires transition, decide or acknowledge API')
        encoded = canonical(payload)
        with self.transaction():
            row = self.connection.execute('SELECT state,payload_json FROM rounds WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()
            if not row:
                raise ValueError('unknown round')
            if row['state'] == state:
                if row['payload_json'] != encoded:
                    raise ValueError('transition identity conflict')
            elif _STATES.index(state) < _STATES.index(row['state']):
                event_id = stable_id('evt', ['round_'+state, [episode_id,round_id]])
                previous = self.connection.execute('SELECT event_json FROM events WHERE event_id=?', (event_id,)).fetchone()
                if not previous or canonical(json.loads(previous[0])['payload']) != encoded:
                    raise ValueError('transition identity conflict')
            elif _STATES.index(state) == _STATES.index(row['state']) + 1:
                self.connection.execute('UPDATE rounds SET state=?,payload_json=? WHERE episode_id=? AND round_id=?', (state,encoded,episode_id,round_id))
                self._event('round_'+state, [episode_id,round_id], payload)
            else:
                raise ValueError('invalid state transition')
        current = self.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()[0]
        return {'episode_id':episode_id, 'round_id':round_id, 'state':current}

    def decide(self, episode_id, round_id, decision: dict, artifact: dict | None) -> dict:
        decision_json = canonical(decision)
        decision_sha = digest(decision)
        with self.transaction():
            ep = self.connection.execute('SELECT * FROM episodes WHERE episode_id=?', (episode_id,)).fetchone()
            rnd = self.connection.execute('SELECT state FROM rounds WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()
            if not ep or not rnd:
                raise ValueError('unknown episode or round')
            submission_id = stable_id('submission', [episode_id,ep['task_id'],round_id,decision_sha])
            old = self.connection.execute('SELECT * FROM outbox WHERE episode_id=? AND round_id=?', (episode_id,round_id)).fetchone()
            payload = {'submission_id':submission_id, 'episode_id':episode_id, 'task_id':ep['task_id'], 'round_id':round_id, 'decision':decision, 'artifact':artifact}
            encoded = canonical(payload)
            if old:
                if old['submission_id'] != submission_id or old['payload_json'] != encoded:
                    raise ValueError('submission identity conflict')
                return {'submission_id':submission_id, 'status':old['status'], 'payload':payload}
            if rnd['state'] != 'evaluated':
                raise ValueError('decision requires evaluated round')
            artifact_id = None
            if artifact is not None:
                path = str(Path(artifact['path']).resolve(strict=True))
                descriptor = Path(path) / '.publication.json'
                manifest = json.loads(descriptor.read_text(encoding='utf-8'))
                checked = validate(path, manifest)
                if Path(path).name != checked['manifest_sha256']:
                    raise ValueError('artifact is not an immutable publication')
                if artifact.get('manifest_sha256') != checked['manifest_sha256']:
                    raise ValueError('artifact manifest hash mismatch')
                _validate_checkpoint(path, manifest, artifact)
                artifact_id = checked['manifest_sha256']
                prior = self.connection.execute('SELECT payload_json FROM artifacts WHERE artifact_id=?', (artifact_id,)).fetchone()
                if prior and prior[0] != canonical(artifact):
                    raise ValueError('artifact identity conflict')
                if not prior:
                    self.connection.execute('INSERT INTO artifacts VALUES (?,?,?,?,?)', (artifact_id,path,canonical(manifest),artifact_id,canonical(artifact)))
            if decision.get('decision') == 'adopt_candidate' and artifact is None:
                raise ValueError('adoption requires a published artifact')
            if decision.get('decision') not in ('adopt_candidate','keep_current'):
                raise ValueError('invalid decision')
            decision_id = stable_id('decision', [episode_id,round_id,decision_sha])
            self.connection.execute('INSERT INTO decisions VALUES (?,?,?,?,?,?)', (decision_id,episode_id,round_id,decision_json,decision_sha,artifact_id))
            self.connection.execute('INSERT INTO outbox VALUES (?,?,?,?,?,?,NULL)', (submission_id,episode_id,round_id,encoded,digest(payload),'proposed'))
            self.connection.execute('UPDATE rounds SET state=?,payload_json=? WHERE episode_id=? AND round_id=?', ('decided',decision_json,episode_id,round_id))
            self._event('round_decided', [episode_id,round_id], payload)
        return {'submission_id':submission_id,'status':'proposed','payload':payload}

    def acknowledge(self, submission_id, ack: dict) -> dict:
        encoded = canonical(ack)
        with self.transaction():
            row = self.connection.execute('SELECT * FROM outbox WHERE submission_id=?', (submission_id,)).fetchone()
            if not row:
                raise ValueError('unknown submission')
            if row['status'] == 'active':
                if row['ack_json'] != encoded:
                    raise ValueError('ack identity conflict')
                return {'submission_id':submission_id,'status':'active'}
            if row['status'] not in ('submitted', 'submission_uncertain'):
                raise ValueError('submission has not been sent or has been rejected')
            if ack.get('submission_id') != submission_id or ack.get('status') != 'accepted':
                raise ValueError('explicit acceptance for this submission required')
            payload = json.loads(row['payload_json'])
            if payload['decision']['decision'] == 'adopt_candidate':
                checkpoint = ack.get('checkpoint')
                artifact = payload['artifact']
                registered = self.connection.execute('SELECT path,manifest_json FROM artifacts WHERE artifact_id=?', (artifact['manifest_sha256'],)).fetchone()
                if not registered:
                    raise ValueError('registered artifact missing')
                manifest = json.loads(registered['manifest_json'])
                validate(registered['path'], manifest)
                if not isinstance(checkpoint, dict):
                    raise ValueError('ack checkpoint must identify the published file')
                _validate_checkpoint(registered['path'], manifest, artifact, checkpoint)
                self.connection.execute('UPDATE episodes SET active_json=? WHERE episode_id=?', (canonical(checkpoint),row['episode_id']))
            self.connection.execute('UPDATE outbox SET status=?,ack_json=? WHERE submission_id=?', ('active',encoded,submission_id))
            self.connection.execute('UPDATE rounds SET state=?,payload_json=? WHERE episode_id=? AND round_id=?', ('submitted',encoded,row['episode_id'],row['round_id']))
            self._event('submission_accepted', submission_id, ack)
        return {'submission_id':submission_id,'status':'active'}

    def active_checkpoint(self, episode_id) -> dict:
        row = self.connection.execute('SELECT active_json FROM episodes WHERE episode_id=?', (episode_id,)).fetchone()
        if not row:
            raise ValueError('unknown episode')
        return json.loads(row[0])

    def pending_submissions(self) -> list:
        return [{'submission_id':r['submission_id'], 'status':r['status'], 'payload':json.loads(r['payload_json'])} for r in self.connection.execute("SELECT * FROM outbox WHERE status != 'active' ORDER BY rowid")]

    def recover(self) -> dict:
        from .recovery import reconcile
        return reconcile(self)

    def export_events(self, path: str) -> dict:
        rows = self.connection.execute('SELECT event_json FROM events ORDER BY rowid').fetchall()
        target = Path(path)
        with target.open('w', encoding='utf-8', newline='\n') as f:
            for row in rows:
                f.write(row[0] + '\n')
        return {'schema_version':1, 'path':str(target), 'events':len(rows)}

    def close(self):
        self.connection.close()
