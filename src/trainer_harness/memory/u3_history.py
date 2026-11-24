"""Frozen, declarative E-case retrieval for the U3 history experiment.

This is a read-only evidence projection, not a policy or a source of current
parent metrics. The caller pins the digest outside the supplied manifest.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone

_HASH = re.compile(r'^[0-9a-f]{64}$')
_FIELDS = ('task_id', 'schema', 'protocol', 'stage', 'train_sha256',
           'selection_sha256', 'gate_sha256', 'parent_sha256')
_STATUSES = {'observed_fact', 'counterexample', 'hypothesis'}


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _time(value):
    if not isinstance(value, str):
        raise ValueError('UTC timestamp required')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError('invalid UTC timestamp') from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError('UTC timestamp required')
    return parsed


def _known(value):
    return value is not None and value != '' and value != 'unknown'


def _validate_case(case, frozen_at, excluded_runs):
    if not isinstance(case, dict):
        raise ValueError('case must be an object')
    required = {'case_id', 'version', 'status', 'source', 'predicates', 'action',
                'parent_outcome', 'candidate_outcome', 'gate_outcome', 'support',
                'counterexamples', 'unknowns', 'invalidating_conditions', 'priority'}
    if set(case) != required or not isinstance(case['case_id'], str) or not case['case_id']:
        raise ValueError('invalid case fields')
    if type(case['version']) is not int or case['version'] < 1 or case['status'] not in _STATUSES:
        raise ValueError('invalid case version/status')
    if type(case['priority']) is not int or not 0 <= case['priority'] <= 100:
        raise ValueError('invalid priority')
    source = case['source']
    source_fields = {'run_id', 'event_id', 'event_sha256', 'content_sha256',
                     'completed_at', 'completed', 'dataset', 'source_kind'}
    if not isinstance(source, dict) or set(source) != source_fields:
        raise ValueError('invalid source')
    if (not _known(source['run_id']) or not _known(source['event_id'])
            or source['run_id'] in excluded_runs or source['completed'] is not True
            or source['dataset'] != 'E' or source['source_kind'] not in ('U2', 'M1', 'WP07_fact')
            or _time(source['completed_at']) >= frozen_at
            or any(not isinstance(source[k], str) or not _HASH.fullmatch(source[k])
                   for k in ('event_sha256', 'content_sha256'))):
        raise ValueError('source is not earlier completed E evidence')
    predicates = case['predicates']
    if not isinstance(predicates, dict) or set(predicates) != set(_FIELDS):
        raise ValueError('all hard applicability predicates required')
    if any(not _known(predicates[k]) for k in _FIELDS):
        raise ValueError('unknown predicate cannot be admitted')
    if any(not isinstance(predicates[k], str) or not _HASH.fullmatch(predicates[k])
           for k in ('train_sha256', 'selection_sha256', 'gate_sha256', 'parent_sha256')):
        raise ValueError('predicate identity must be a SHA-256')
    if predicates['protocol'] not in ('L', 'P'):
        raise ValueError('unsupported protocol')
    for key in ('action', 'parent_outcome', 'candidate_outcome', 'gate_outcome', 'support'):
        if not isinstance(case[key], dict) or not case[key]:
            raise ValueError('missing case evidence: ' + key)
    for key in ('counterexamples', 'unknowns', 'invalidating_conditions'):
        if not isinstance(case[key], list):
            raise ValueError('missing case evidence list: ' + key)
    # Strategy promotion is deliberately outside this evidence-only schema.
    if any(k in case['action'] for k in ('policy', 'rule', 'instruction', 'strategy')):
        raise ValueError('strategies are not evidence cases')


def validate_manifest(manifest, expected_sha256):
    """Validate a pre-frozen manifest against a trusted, externally pinned hash."""
    if not isinstance(expected_sha256, str) or not _HASH.fullmatch(expected_sha256):
        raise ValueError('trusted manifest hash required')
    if not isinstance(manifest, dict) or set(manifest) != {
            'version', 'frozen_at', 'excluded_run_ids', 'cases', 'preregistered'}:
        raise ValueError('invalid frozen manifest')
    if digest(manifest) != expected_sha256 or manifest['version'] != 'u3-history-v1':
        raise ValueError('history manifest hash/version mismatch')
    at = _time(manifest['frozen_at'])
    excluded = manifest['excluded_run_ids']
    if not isinstance(excluded, list) or any(not isinstance(x, str) or not x for x in excluded):
        raise ValueError('invalid excluded runs')
    if not isinstance(manifest['cases'], list) or not isinstance(manifest['preregistered'], dict):
        raise ValueError('invalid manifest entries')
    prereg = manifest['preregistered']
    if set(prereg) != {'expected_match', 'expected_rejection'} or not all(
            isinstance(prereg[x], dict) and set(prereg[x]) == set(_FIELDS)
            for x in prereg):
        raise ValueError('match and rejection must be preregistered')
    ids = set()
    for case in manifest['cases']:
        _validate_case(case, at, excluded)
        if case['case_id'] in ids:
            raise ValueError('duplicate case id')
        ids.add(case['case_id'])
    def matches(probe, case):
        return all(_known(probe[k]) and type(probe[k]) is type(case['predicates'][k])
                   and probe[k] == case['predicates'][k] for k in _FIELDS)
    if not any(matches(prereg['expected_match'], c) for c in manifest['cases']):
        raise ValueError('preregistered match has no eligible case')
    if any(matches(prereg['expected_rejection'], c) for c in manifest['cases']):
        raise ValueError('preregistered rejection unexpectedly matches')
    return manifest


def select_cases(manifest, expected_sha256, current):
    """Return up to three exact matches; unknown inputs cannot match.

    The host, not the model or a historical case, constructs current from its
    released state. No dynamic expressions, model calls, or mutable DB reads.
    """
    validate_manifest(manifest, expected_sha256)
    if not isinstance(current, dict) or set(current) != set(_FIELDS):
        raise ValueError('trusted current predicates required')
    if any(not _known(current[k]) for k in _FIELDS):
        return []
    cases = [case for case in manifest['cases']
             if all(type(current[k]) is type(case['predicates'][k])
                    and current[k] == case['predicates'][k] for k in _FIELDS)]
    cases.sort(key=lambda case: (-case['priority'], case['case_id']))
    return copy.deepcopy(cases[:3])


def apply_history(context, arm, manifest=None, expected_sha256=None, current=None):
    """Preserve H0 byte-for-byte semantically; H1 adds cases only on a match."""
    if arm not in ('H0', 'H1'):
        raise ValueError('unsupported history arm')
    if arm == 'H0':
        return copy.deepcopy(context)
    selected = select_cases(manifest, expected_sha256, current)
    result = copy.deepcopy(context)
    if selected:
        if not isinstance(result, dict) or not isinstance(result.get('payload'), dict):
            raise ValueError('invalid context payload')
        if 'history_cases' in result['payload']:
            raise ValueError('history projection collision')
        result['payload']['history_cases'] = selected
    return result
