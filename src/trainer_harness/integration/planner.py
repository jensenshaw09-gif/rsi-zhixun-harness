"""Bounded planner interface; M1 uses a deterministic one-epoch rule.

No model invocation is performed here.  The integration caller must construct
the observation solely from the current released round and validate the result
against the executor and gate contracts before taking any action.
"""
from __future__ import annotations

import json


def fixed_rule(observation, previous_result=None):
    """Return M1's fixed recommendation for an already released round.

    Keep the contract deliberately narrow: paths, row contents and labels are
    not accepted.  A later planner can consume the same bounded input together
    with actual previous-result metadata; it must not change the M1 rule.
    """
    if not isinstance(observation, dict) or set(observation) != {
            'task_id', 'round_id', 'released_train_rows', 'parent_checkpoint_sha256'}:
        raise ValueError('invalid bounded observation')
    task = observation['task_id']
    sha = observation['parent_checkpoint_sha256']
    if (task not in ('A', 'B', 'C') or type(observation['round_id']) is not int
            or not 1 <= observation['round_id'] <= 10
            or type(observation['released_train_rows']) is not int
            or observation['released_train_rows'] < 1 or not isinstance(sha, str)
            or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)):
        raise ValueError('invalid current round identity')
    if previous_result is not None:
        if not isinstance(previous_result, dict) or set(previous_result) != {
                'round_id', 'decision', 'reason'}:
            raise ValueError('invalid previous real result')
        if (type(previous_result['round_id']) is not int
                or previous_result['round_id'] != observation['round_id'] - 1
                or previous_result['decision'] not in ('adopt_candidate', 'keep_current')
                or not isinstance(previous_result['reason'], str)
                or not previous_result['reason'] or len(previous_result['reason']) > 256):
            raise ValueError('previous result does not match preceding round')
    if len(json.dumps([observation, previous_result], allow_nan=False)) > 2048:
        raise ValueError('planner input exceeds bounded size')
    return {'extra_epochs': 1, 'learning_rate_multiplier': 0.3,
            'batch_size': 256 if task == 'C' else 128, 'policy': 'm1-fixed-v1'}
