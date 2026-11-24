"""Conservative restart reconciliation for the authoritative RunStore.

Caller must have exclusive ownership of the episode: a running row on entry is
considered interrupted. No candidate, budget, or remote submission is replayed.
"""
from __future__ import annotations

import json
from pathlib import Path

from ._common import digest, stable_id
from .artifacts import validate
from .store import _validate_checkpoint
from .submission import _set_status, query_submission


def reconcile(store, artifacts_root=None, platform=None) -> dict:
    if store.connection.in_transaction:
        raise ValueError('reconcile requires a committed connection')
    db = store.connection
    integrity = [r[0] for r in db.execute('PRAGMA integrity_check')]
    foreign_keys = [list(r) for r in db.execute('PRAGMA foreign_key_check')]
    result = {'schema_version': 1, 'integrity': integrity, 'foreign_key_violations': foreign_keys,
              'registered': [], 'orphans': [], 'interrupted': [], 'submissions': [],
              'status': 'ok', 'unverified': ['Linux power loss and directory fsync',
              'external platform exactly-once semantics']}
    if integrity != ['ok'] or foreign_keys:
        result['status'] = 'blocked'
        return result

    registered_paths = set()
    for row in db.execute('SELECT * FROM artifacts ORDER BY artifact_id').fetchall():
        entry = {'artifact_id': row['artifact_id'], 'path': row['path'], 'valid': False}
        registered_paths.add(str(Path(row['path']).resolve()))
        try:
            manifest = json.loads(row['manifest_json'])
            artifact = json.loads(row['payload_json'])
            checked = validate(row['path'], manifest)
            if (checked['manifest_sha256'] != row['manifest_sha256'] or
                    row['artifact_id'] != row['manifest_sha256'] or
                    Path(row['path']).name != row['manifest_sha256'] or
                    artifact.get('manifest_sha256') != row['manifest_sha256'] or
                    str(Path(artifact['path']).resolve()) != str(Path(row['path']).resolve())):
                raise ValueError('registered publication identity mismatch')
            _validate_checkpoint(row['path'], manifest, artifact)
            entry['valid'] = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry['error'] = str(exc)
            result['status'] = 'blocked'
        result['registered'].append(entry)

    if artifacts_root is not None:
        root = Path(artifacts_root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError('artifacts_root must be a directory')
        for path in sorted(root.iterdir(), key=lambda p: p.name):
            if str(path.resolve()) in registered_paths:
                continue
            item = {'path': str(path), 'disposition': 'quarantined_unregistered',
                    'valid_publication': False}
            try:
                if path.is_symlink() or not path.is_dir():
                    raise ValueError('not a regular publication directory')
                manifest = json.loads((path / '.publication.json').read_text(encoding='utf-8'))
                checked = validate(str(path), manifest)
                if path.name != checked['manifest_sha256']:
                    raise ValueError('publication name differs from manifest hash')
                item['valid_publication'] = True
                item['manifest_sha256'] = checked['manifest_sha256']
            except (OSError, ValueError, KeyError, TypeError) as exc:
                item['reason'] = str(exc)
            result['orphans'].append(item)

    if result['status'] == 'blocked':
        return result

    for row in db.execute("SELECT episode_id,round_id,payload_json FROM rounds WHERE state='running' ORDER BY episode_id,round_id").fetchall():
        identity = [row['episode_id'], row['round_id']]
        prefix = 'integration-attempt-' + digest([row['episode_id'], row['round_id'], 'execute', 'train'])
        completed = db.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?', (prefix+'-result',)).fetchone()
        if completed and digest(json.loads(completed['event_json'])) != completed['event_sha256']:
            result['status'] = 'blocked'
            return result
        status = 'measurement_interrupted' if completed else 'failed_interrupted'
        reason = ('training result recorded; coordinator measurement interrupted; cost unknown' if completed
                  else 'training result missing after interruption; cost unknown')
        event = {'event_id': stable_id('evt', ['recovery_interrupted_v2', identity]),
                 'type': 'recovery_interrupted', 'identity': identity,
                 'payload': {'status': status, 'cost': None, 'reason': reason}}
        store.append_event(event)
        result['interrupted'].append({'episode_id': row['episode_id'], 'round_id': row['round_id'],
                                      'status': status, 'event_id': event['event_id'],
                                      'action': 'retain_parent_and_candidate_evidence; no automatic retry'})

    for pending in store.pending_submissions():
        sid, state = pending['submission_id'], pending['status']
        if state == 'proposed':
            result['submissions'].append({'submission_id': sid, 'status': state,
                                          'action': 'deliver_same_id_after_reconciliation'})
        elif state in ('submitted', 'submission_uncertain'):
            if platform is None:
                if state == 'submitted':
                    _set_status(store, sid, 'submission_uncertain', {'reason': 'restart without platform query'})
                outcome = {'submission_id': sid, 'status': 'submission_uncertain'}
            else:
                try:
                    outcome = query_submission(store, platform, sid)
                except (NotImplementedError, OSError, TimeoutError) as exc:
                    current = next(p for p in store.pending_submissions() if p['submission_id'] == sid)
                    if current['status'] == 'submitted':
                        _set_status(store, sid, 'submission_uncertain', {'reason': 'platform query failed'})
                    outcome = {'submission_id': sid, 'status': 'submission_uncertain', 'error': str(exc)}
            result['submissions'].append(dict(outcome, action='query_only_no_resend'))
        else:
            result['submissions'].append({'submission_id': sid, 'status': state, 'action': 'retain_parent'})
    return result
