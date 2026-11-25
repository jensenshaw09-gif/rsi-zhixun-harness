"""Durable launch intent and bounded, nonblocking executor event collection.

This is a building block, not a replay implementation. The caller remains
responsible for the budget settlement, gate, submission and tracker projection.
An interrupted or already completed intent is deliberately never relaunched.
"""
from __future__ import annotations

from trainer_harness.executor import api as executor
import json

from trainer_harness.runtime._common import canonical, digest


class LifecycleBuffer:
    """Collect at most ``limit`` callback references without I/O or sleeping."""

    def __init__(self, limit=1024):
        if type(limit) is not int or not 2 <= limit <= 4096:
            raise ValueError('invalid lifecycle buffer limit')
        self.limit = limit
        self.events = []
        self.dropped = 0

    def __call__(self, event):
        if len(self.events) < self.limit:
            self.events.append(event)
        else:
            self.dropped += 1


def invoke_once(store, episode_id, round_id, reservation_id, operation, operation_id,
                spec, output_dir):
    """Launch an executor operation once after its intent and reservation persist.

    Any persisted intent is ambiguous until reconciled, even if no result event
    exists. A duplicate launch is refused instead of guessing or retraining.
    """
    if operation not in ('execute', 'predict') or not isinstance(operation_id, str) or not operation_id:
        raise ValueError('valid operation and unique operation_id required')
    identity = digest([episode_id, round_id, operation, operation_id])
    prefix = 'integration-attempt-' + identity
    intent = {'event_id': prefix + '-intent', 'type': 'integration_attempt_intent',
              'episode_id': episode_id, 'round_id': round_id, 'operation': operation,
              'operation_id': operation_id, 'reservation_id': reservation_id,
              'spec': spec, 'output_dir': str(output_dir)}
    with store.transaction():
        reservation = store.connection.execute(
            'SELECT episode_id,round_id,status FROM reservations WHERE reservation_id=?',
            (reservation_id,)).fetchone()
        if not reservation or tuple(reservation) != (episode_id, round_id, 'reserved'):
            raise ValueError('active reservation for this round required')
        if store.connection.execute('SELECT 1 FROM events WHERE event_id=?', (intent['event_id'],)).fetchone():
            raise ValueError('existing attempt intent requires reconciliation; automatic retry forbidden')
        store.append_event(intent)
    buffer = LifecycleBuffer()
    try:
        result = getattr(executor, operation)(spec, str(output_dir), event_callback=buffer)
    except Exception as exc:
        # Execution may have started; its actual cost and completion are unknown.
        store.append_event({'event_id': prefix + '-exception', 'type': 'integration_attempt_exception',
                            'episode_id': episode_id, 'round_id': round_id,
                            'operation_id': operation_id, 'reason': type(exc).__name__ + ': ' + str(exc),
                            'cost': None})
        raise
    with store.transaction():
        for index, event in enumerate(buffer.events):
            store.append_event({'event_id': prefix + '-lifecycle-' + str(index),
                                'type': 'integration_executor_lifecycle', 'episode_id': episode_id,
                                'round_id': round_id, 'operation_id': operation_id,
                                'sequence': index, 'payload': event})
        store.append_event({'event_id': prefix + '-result', 'type': 'integration_attempt_result',
                            'episode_id': episode_id, 'round_id': round_id,
                            'operation_id': operation_id, 'lifecycle_dropped': buffer.dropped,
                            'result': result})
    return {'result': result, 'lifecycle_dropped': buffer.dropped,
            'must_keep': bool(buffer.dropped), 'intent_event_id': intent['event_id']}


def recover_or_invoke(store, episode_id, round_id, reservation_id, operation,
                      operation_id, spec, output_dir):
    """Reuse a durable result, or invoke once only when no intent exists.

    An intent without a result is deliberately *not* retried.  This distinction
    is essential after interruption: absence of a result is not evidence that
    the external process did not run.  Identity includes the complete spec,
    reservation and destination, so an old result cannot satisfy a changed call.
    """
    if operation not in ('execute', 'predict') or not isinstance(operation_id, str) or not operation_id:
        raise ValueError('valid operation and unique operation_id required')
    identity = digest([episode_id, round_id, operation, operation_id])
    prefix = 'integration-attempt-' + identity
    expected = {'event_id': prefix + '-intent', 'type': 'integration_attempt_intent',
                'episode_id': episode_id, 'round_id': round_id, 'operation': operation,
                'operation_id': operation_id, 'reservation_id': reservation_id,
                'spec': spec, 'output_dir': str(output_dir)}
    row = store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',
                                   (expected['event_id'],)).fetchone()
    if not row:
        return invoke_once(store, episode_id, round_id, reservation_id, operation,
                           operation_id, spec, output_dir)
    intent = json.loads(row[0])
    if digest(intent) != row[1]:
        raise ValueError('persisted attempt intent hash mismatch')
    if canonical(intent) != canonical(expected):
        raise ValueError('persisted attempt identity differs from requested operation')
    row = store.connection.execute('SELECT event_json,event_sha256 FROM events WHERE event_id=?',
                                   (prefix + '-result',)).fetchone()
    if not row:
        raise ValueError('existing attempt intent requires reconciliation; automatic retry forbidden')
    event = json.loads(row[0])
    if digest(event) != row[1]:
        raise ValueError('persisted attempt result hash mismatch')
    dropped = event['lifecycle_dropped']
    return {'result': event['result'], 'lifecycle_dropped': dropped,
            'must_keep': bool(dropped), 'intent_event_id': expected['event_id'],
            'recovered': True}
