"""Explicit local adapter simulation; no claims about an official platform."""
from __future__ import annotations
from ._common import canonical
import json
import os
from pathlib import Path


class LocalStub:
    def __init__(self, mode='sync', supports_query=True, receipt_dir=None):
        if mode not in ('sync', 'receipt_then_reject', 'async_ack_lost'):
            raise ValueError('unknown local stub mode')
        self.mode = mode
        self.supports_query = supports_query
        self.receipts = {}
        self.receipt_dir = Path(receipt_dir).resolve() if receipt_dir else None
        if self.receipt_dir is not None:
            self.receipt_dir.mkdir(parents=True, exist_ok=True)

    def send(self, submission_id, payload):
        encoded = canonical(payload)
        previous = self._receipt(submission_id)
        if previous and previous['payload_json'] != encoded:
            raise ValueError('submission identity conflict')
        decision = payload['decision']
        ack = {'submission_id':submission_id, 'status':'accepted', 'source':'local_stub'}
        if decision['decision'] == 'adopt_candidate':
            ack['checkpoint'] = {'sha256':payload['artifact']['checkpoint_sha256'], 'path':payload['artifact'].get('checkpoint_path')}
        if self.mode == 'receipt_then_reject':
            ack = {'submission_id':submission_id,'status':'rejected','source':'local_stub'}
        self.receipts[submission_id] = {'payload_json':encoded, 'ack':ack}
        if self.receipt_dir is not None:
            target = self.receipt_dir / (submission_id + '.json')
            if not target.exists():
                tmp = target.with_suffix('.tmp')
                with tmp.open('x', encoding='utf-8') as f:
                    f.write(canonical(self.receipts[submission_id])); f.flush(); os.fsync(f.fileno())
                os.replace(tmp, target)
        if self.mode == 'async_ack_lost':
            return None
        return ack

    def _receipt(self, submission_id):
        if not submission_id.startswith('submission-') or any(c not in '0123456789abcdef' for c in submission_id[len('submission-'):]):
            raise ValueError('invalid submission identity')
        if self.receipt_dir is not None:
            target = self.receipt_dir / (submission_id + '.json')
            if target.is_file():
                return json.loads(target.read_text(encoding='utf-8'))
        return self.receipts.get(submission_id)

    def query(self, submission_id):
        if not self.supports_query:
            raise NotImplementedError('query unsupported')
        receipt = self._receipt(submission_id)
        return None if receipt is None else dict(receipt['ack'])


def _set_status(store, submission_id, status, evidence):
    with store.transaction():
        row = store.connection.execute('SELECT status FROM outbox WHERE submission_id=?', (submission_id,)).fetchone()
        if not row:
            raise ValueError('unknown submission')
        if row['status'] == 'active':
            raise ValueError('already active')
        store.connection.execute('UPDATE outbox SET status=? WHERE submission_id=?', (status,submission_id))
        store.append_event({'event_id':'submission-status:'+submission_id+':'+status, 'type':'submission_'+status, 'submission_id':submission_id, 'evidence':evidence})


def deliver(store, adapter, submission_id):
    if store.connection.in_transaction:
        raise ValueError('delivery requires a committed outer transaction')
    matches = [x for x in store.pending_submissions() if x['submission_id'] == submission_id]
    if not matches:
        raise ValueError('unknown or active submission')
    pending = matches[0]
    if pending['status'] != 'proposed':
        raise ValueError('already sent or uncertain; query/reconcile instead')
    # Record intent before the external call: a crash in this window requires reconciliation.
    _set_status(store, submission_id, 'submitted', {'meaning':'send intent persisted; remote outcome unknown'})
    try:
        ack = adapter.send(submission_id, pending['payload'])
    except Exception:
        _set_status(store, submission_id, 'submission_uncertain', {'reason':'send outcome unknown'})
        raise
    return _resolve(store, submission_id, ack)


def _resolve(store, submission_id, ack):
    if ack is None:
        _set_status(store, submission_id, 'submission_uncertain', {'reason':'acknowledgement unavailable'})
        return {'submission_id':submission_id,'status':'submission_uncertain'}
    if ack.get('submission_id') != submission_id:
        raise ValueError('ack identity mismatch')
    if ack.get('status') == 'accepted':
        return store.acknowledge(submission_id, ack)
    if ack.get('status') == 'rejected':
        _set_status(store, submission_id, 'rejected', {'ack':ack})
        return {'submission_id':submission_id,'status':'rejected'}
    _set_status(store, submission_id, 'submission_uncertain', {'reason':'ack is not conclusive'})
    return {'submission_id':submission_id,'status':'submission_uncertain'}


def query_submission(store, adapter, submission_id):
    if store.connection.in_transaction:
        raise ValueError('query requires a committed outer transaction')
    matches = [x for x in store.pending_submissions() if x['submission_id'] == submission_id]
    if not matches or matches[0]['status'] not in ('submitted','submission_uncertain'):
        raise ValueError('submission is not awaiting reconciliation')
    try:
        ack = adapter.query(submission_id)
    except NotImplementedError:
        if matches[0]['status'] != 'submission_uncertain':
            _set_status(store, submission_id, 'submission_uncertain', {'reason':'query unsupported'})
        return {'submission_id':submission_id,'status':'submission_uncertain'}
    if ack is None and matches[0]['status'] == 'submission_uncertain':
        return {'submission_id':submission_id,'status':'submission_uncertain'}
    return _resolve(store, submission_id, ack)
