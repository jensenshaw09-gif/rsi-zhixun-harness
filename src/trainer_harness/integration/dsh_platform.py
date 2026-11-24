"""Bridge the RunStore outbox to the provisional local-file platform.

The platform's ID is derived from its own envelope and is not the RunStore
submission ID.  A mapping is committed before a send; recovery queries that
same platform ID and never repeats a possibly executed submission.
"""
from __future__ import annotations

import json

from trainer_harness.platform import CONTRACT, digest as platform_digest, submission_id
from trainer_harness.runtime._common import canonical, digest, stable_id


class LocalPlatformBridge:
    def __init__(self, store, platform, episode_id, references):
        """references(payload, envelope) returns checkpoint/prediction/resource refs."""
        self.store = store
        self.platform = platform
        self.episode_id = episode_id
        self.references = references
        self.templates = json.loads(canonical(platform.envelopes))
        if any(x.get('protocol') != 'L' for x in self.templates):
            raise ValueError('unsupported_protocol')

    def _event(self, event_id):
        row = self.store.connection.execute(
            'SELECT event_json,event_sha256 FROM events WHERE event_id=?', (event_id,)).fetchone()
        if not row:
            return None
        value = json.loads(row[0])
        if digest(value) != row[1]:
            raise ValueError('platform mapping event hash mismatch')
        return value

    def confirm_pending(self):
        rows = self.platform.db.execute('SELECT idx,envelope_hash,status FROM batch ORDER BY idx').fetchall()
        if rows and rows[-1][2] in ('receipt_pending_ack', 'acknowledged'):
            idx = rows[-1][0]
            rnd = self.templates[idx]['round_id']
            out = self.store.connection.execute(
                'SELECT submission_id,status,payload_json,payload_sha256,ack_json FROM outbox WHERE episode_id=? AND round_id=?',
                (self.episode_id, rnd)).fetchone()
            if not out or out[1] != 'active':
                raise ValueError('RunStore acknowledgement required before next release')
            budget = self.store.connection.execute(
                'SELECT status,unknown_json FROM reservations WHERE episode_id=? AND round_id=?',
                (self.episode_id, rnd)).fetchone()
            if not budget or budget[0] != 'settled' or json.loads(budget[1] or '{}'):
                raise ValueError('settled industrial cost required before next release')
            receipt = self.platform.db.execute('SELECT id FROM receipts WHERE batch_idx=?', (idx,)).fetchone()
            if not receipt:
                raise ValueError('platform receipt missing')
            mapping = self._event(stable_id('dsh-submission-map', out[0]))
            payload = json.loads(out[2])
            if (digest(payload) != out[3] or not mapping or mapping['platform_submission_id'] != receipt[0]
                    or mapping['runstore_payload_sha256'] != out[3]
                    or canonical(self._translate(mapping, self.platform.query(receipt[0]), payload)) != out[4]):
                raise ValueError('platform receipt and RunStore acknowledgement differ')
            if rows[-1][2] == 'receipt_pending_ack':
                self.platform.acknowledge(receipt[0])
            rows = self.platform.db.execute('SELECT idx,envelope_hash,status FROM batch ORDER BY idx').fetchall()
        return None

    def next_batch(self):
        self.confirm_pending()
        rows = self.platform.db.execute('SELECT idx,envelope_hash,status FROM batch ORDER BY idx').fetchall()
        if rows and rows[-1][2] == 'released':
            idx, expected, _ = rows[-1]
            event = self._event(stable_id('dsh-release', [self.episode_id, idx]))
            if not event or platform_digest(event['envelope']) != expected:
                raise ValueError('released batch lacks matching durable envelope')
            self.platform.envelopes[idx] = event['envelope']
            return event['envelope']
        idx = len(rows)
        if idx >= len(self.templates):
            return None
        envelope = dict(self.templates[idx])
        if envelope['episode_id'] != self.episode_id:
            raise ValueError('batch episode mismatch')
        envelope['parent_checkpoint_sha256'] = self.store.active_checkpoint(self.episode_id)['sha256']
        event = {'event_id': stable_id('dsh-release', [self.episode_id, idx]),
                 'type': 'dsh_platform_release', 'template_sha256': platform_digest(self.templates[idx]),
                 'envelope': envelope}
        self.store.append_event(event)
        self.platform.envelopes[idx] = envelope
        released = self.platform.next_batch()
        if released != envelope:
            raise ValueError('platform returned different envelope')
        return released

    def send(self, runstore_id, payload):
        if payload.get('submission_id') != runstore_id or payload.get('episode_id') != self.episode_id:
            raise ValueError('outbox identity mismatch')
        outbox = self.store.connection.execute(
            'SELECT payload_json,payload_sha256,status FROM outbox WHERE submission_id=?',
            (runstore_id,)).fetchone()
        if (not outbox or outbox[2] != 'submitted' or outbox[0] != canonical(payload)
                or outbox[1] != digest(payload)):
            raise ValueError('committed outbox send intent required')
        rid = payload['round_id']
        rows = self.platform.db.execute('SELECT idx,status FROM batch ORDER BY idx DESC LIMIT 1').fetchone()
        if not rows or rows[1] != 'released':
            raise ValueError('no current released batch')
        event = self._event(stable_id('dsh-release', [self.episode_id, rows[0]]))
        if not event or event['envelope']['round_id'] != rid:
            raise ValueError('current release identity mismatch')
        envelope = event['envelope']
        refs = self.references(payload, envelope)
        if not isinstance(refs, dict) or set(refs) != {'checkpoint_ref', 'prediction_ref', 'resource_ref'}:
            raise ValueError('three exact artifact references required')
        verdict = payload['decision']
        kind = verdict.get('decision')
        if kind not in ('keep_current', 'adopt_candidate'):
            raise ValueError('unsupported decision')
        selected = (payload.get('artifact') or {}).get('checkpoint_sha256') if kind == 'adopt_candidate' else envelope['parent_checkpoint_sha256']
        if refs['checkpoint_ref'].get('sha256') != selected:
            raise ValueError('platform checkpoint does not match RunStore decision')
        body = {k: envelope[k] for k in ('contract_version', 'run_id', 'episode_id', 'task_id',
                                         'round_id', 'batch_id', 'parent_checkpoint_sha256')}
        body.update(decision='keep' if kind == 'keep_current' else 'adopt',
                    reason=verdict.get('primary_reason'), **refs)
        decision_sha = platform_digest(body)
        platform_id = submission_id(self.episode_id, envelope['task_id'], rid, decision_sha)
        decision = dict(body, submission_id=platform_id, decision_digest=decision_sha)
        mapping = {'event_id': stable_id('dsh-submission-map', runstore_id),
                   'type': 'dsh_submission_mapping', 'runstore_submission_id': runstore_id,
                   'runstore_payload_sha256': digest(payload), 'platform_submission_id': platform_id,
                   'platform_payload_sha256': platform_digest(decision), 'platform_payload': decision}
        self.store.append_event(mapping)
        return self._translate(mapping, self.platform.submit(decision), payload)

    def query(self, runstore_id):
        mapping = self._event(stable_id('dsh-submission-map', runstore_id))
        if not mapping:
            return None
        row = self.store.connection.execute('SELECT payload_json,payload_sha256 FROM outbox WHERE submission_id=?',
                                            (runstore_id,)).fetchone()
        if not row:
            raise ValueError('mapped outbox missing')
        payload = json.loads(row[0])
        if digest(payload) != row[1] or row[1] != mapping['runstore_payload_sha256']:
            raise ValueError('mapped outbox hash mismatch')
        receipt = self.platform.query(mapping['platform_submission_id'])
        return None if receipt is None else self._translate(mapping, receipt, payload)

    @staticmethod
    def _translate(mapping, receipt, payload):
        if (receipt.get('contract_version') != CONTRACT or receipt.get('status') != 'accepted'
                or receipt.get('submission_id') != mapping['platform_submission_id']
                or receipt.get('payload_sha256') != mapping['platform_payload_sha256']
                or receipt.get('checkpoint_sha256') != mapping['platform_payload']['checkpoint_ref']['sha256']):
            raise ValueError('platform receipt identity mismatch')
        ack = {'submission_id': mapping['runstore_submission_id'], 'status': 'accepted',
               'source': 'local_file', 'platform_submission_id': mapping['platform_submission_id'],
               'platform_payload_sha256': mapping['platform_payload_sha256']}
        if payload['decision']['decision'] == 'adopt_candidate':
            ack['checkpoint'] = {'path': payload['artifact']['checkpoint_path'],
                                 'sha256': payload['artifact']['checkpoint_sha256']}
        return ack


class ReleasedReplayAdapter:
    """LocalFileAdapter facade materializing only the current released plan bytes.

    The frozen batch list contains metadata only. Future data is not copied or
    read until next_batch, which LocalPlatformBridge guards by ACK/settlement.
    """
    def __init__(self, plan, run_id, episode_id, output_root, count, task_id='A', *, resume=False):
        from pathlib import Path
        from trainer_harness.platform import LocalFileAdapter
        if task_id not in ('A', 'B', 'C'):
            raise ValueError('unknown task')
        self.plan = plan
        self.root = Path(output_root)
        self.inputs = self.root / 'input'
        self.inputs.mkdir(parents=True, exist_ok=resume)
        self.sources = {}
        keys = ('sha256', 'bytes', 'rows', 'purpose', 'label_status', 'released_round',
                'allowed_train', 'allowed_selection', 'allowed_final')
        envelopes = []
        for index in range(count):
            release = plan['tasks'][task_id]['rounds'][index]
            if release.get('protocol') != 'L':
                raise ValueError('unsupported_protocol')
            envelope = {'contract_version': CONTRACT, 'run_id': run_id, 'episode_id': episode_id,
                        'task_id': task_id, 'round_id': release['round_id'], 'batch_id': task_id + '-' + str(index + 1),
                        'protocol': 'L', 'parent_checkpoint_sha256': plan['tasks'][task_id]['initial_checkpoint_sha256']}
            for kind in ('train_manifest', 'selection_manifest'):
                source = release[kind]
                if source.get('rows', 0) < 1:
                    raise ValueError('empty_batch')
                name = str(index + 1) + '-' + kind + '.jsonl'
                self.sources[name] = source
                envelope[kind] = dict({key: source[key] for key in keys}, path=name)
            envelopes.append(envelope)
        if not envelopes:
            raise ValueError('empty_batch')
        if resume:
            import sqlite3
            database = self.root / 'platform' / 'platform.sqlite'
            if not database.is_file():
                raise ValueError('existing platform state required')
            con = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                old = con.execute("SELECT v FROM meta WHERE k='plan_hash'").fetchone()
                if not old or old[0] != platform_digest(envelopes):
                    raise ValueError('batch plan identity changed')
            finally:
                con.close()
        self.adapter = LocalFileAdapter(self.inputs, self.root, self.root / 'platform', envelopes,
                                       {'labels_released_before_training': True, 'protocol': 'L'})

    @property
    def db(self): return self.adapter.db
    @property
    def envelopes(self): return self.adapter.envelopes

    def next_batch(self):
        import shutil
        from trainer_harness.dataflow.api import digest as file_digest
        index = self.db.execute('SELECT count(*) FROM batch').fetchone()[0]
        prior = self.db.execute('SELECT status FROM batch ORDER BY idx DESC LIMIT 1').fetchone()
        if prior and prior[0] != 'acknowledged':
            raise ValueError('previous batch awaiting acknowledgement')
        if index < len(self.envelopes):
            for kind in ('train_manifest', 'selection_manifest'):
                manifest = self.envelopes[index][kind]
                source = self.sources[manifest['path']]
                target = self.inputs / manifest['path']
                if file_digest(source['path']) != source['sha256']:
                    raise ValueError('released data content changed')
                if not target.exists():
                    shutil.copyfile(source['path'], target)
                if file_digest(target) != source['sha256']:
                    raise ValueError('materialized data content changed')
        return self.adapter.next_batch()

    def submit(self, decision): return self.adapter.submit(decision)
    def query(self, sid): return self.adapter.query(sid)
    def acknowledge(self, sid): return self.adapter.acknowledge(sid)
    def close(self): return self.adapter.close()
