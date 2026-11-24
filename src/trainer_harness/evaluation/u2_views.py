"""Versioned projection of host-released summary and prediction evidence.

The host supplies the actual current dataset and prediction manifests, not
model-supplied rows. Group labels are explicit metadata; no lifecycle stage is
inferred from targets or future observations. This module performs no effects
other than reading those already released files.
"""
from copy import deepcopy
import hashlib

from trainer_harness.evaluation.summary import canonical_bytes, _read_manifest, _predictions, _metrics
from trainer_harness.dsh_tools.service import _safe

VERSION = 'u2-views-v1'
MIN_SUPPORT = 30


def _digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _status(n, metrics):
    return 'unknown' if not n or metrics is None else ('low_support' if n < MIN_SUPPORT else 'supported')


def _groups(task, rows, predictions, labels, key, enabled=True):
    grouped = {}
    missing = 0
    for i, row in enumerate(rows):
        value = (row.get('meta') or {}).get(key) if enabled else None
        if not isinstance(value, (str, int)) or isinstance(value, bool) or value == '':
            missing += 1
            continue
        value = str(value)
        grouped.setdefault(value, []).append(i)
    result = []
    for value, indexes in sorted(grouped.items()):
        subset = [rows[i] for i in indexes]
        pred = [predictions[i] for i in indexes] if predictions is not None else None
        metrics = _metrics(task, subset, pred, labels)
        result.append({'value': value, 'support': len(indexes), 'status': _status(len(indexes), metrics), 'metrics': metrics})
    return {'metadata_field': key, 'status': 'available' if result else 'unknown',
            'missing_metadata_support': missing, 'groups': result}


def build_views(task_id, summary, released_predictions, released_metadata, history, budget, identity):
    """Return overview and registry for the frozen U2 interface.

    released_metadata is the current manifest used by summarize; predictions is
    its completed prediction manifest or None. identity supplies round_id and
    parent_checkpoint_sha256. history is None in round one and the trusted
    completed_feedback object in round two. All are host-owned inputs.
    """
    if task_id not in ('A', 'B', 'C') or not isinstance(summary, dict) or not isinstance(identity, dict):
        raise ValueError('invalid task, summary or identity')
    rid = identity.get('round_id')
    if type(rid) is not int or rid not in (1, 2):
        raise ValueError('only U2 rounds 1 and 2 are supported')
    if summary.get('task') != task_id or not _sha(summary.get('summary_sha256')) or _digest({k: v for k, v in summary.items() if k != 'summary_sha256'}) != summary['summary_sha256']:
        raise ValueError('summary identity or hash mismatch')
    manifest = released_metadata
    if (not isinstance(manifest, dict) or manifest != summary.get('current_manifest')
            or manifest.get('task_id') != task_id or manifest.get('allowed_final') is True
            or manifest.get('allowed_final_eval') is True
            or not (manifest.get('allowed_train') is True or manifest.get('allowed_selection') is True)
            or type(manifest.get('released_round')) is not int or not 0 <= manifest['released_round'] <= rid
            or manifest.get('label_status') not in ('available', 'unavailable')):
        raise ValueError('current manifest is not a legal released T/S input')
    parent = identity.get('parent_checkpoint_sha256')
    if not _sha(parent) or parent != summary.get('prediction_checkpoint_sha256'):
        raise ValueError('parent checkpoint mismatch')
    rows = _read_manifest(manifest, task_id)
    reference = summary.get('reference_manifest')
    if (not isinstance(reference, dict) or reference.get('task_id') != task_id
            or reference.get('allowed_final') is True or reference.get('allowed_final_eval') is True
            or not (reference.get('allowed_train') is True or reference.get('allowed_selection') is True)
            or type(reference.get('released_round')) is not int
            or not 0 <= reference['released_round'] <= rid):
        raise ValueError('reference manifest is not a legal released T/S input')
    _read_manifest(reference, task_id)
    pred = _predictions(released_predictions, manifest, rows, parent, task_id)
    if len(rows) != summary.get('sample_count'):
        raise ValueError('summary count mismatch')
    labels = manifest['label_status']
    metrics = _metrics(task_id, rows, pred, labels)
    if metrics != summary.get('supervised_metrics'):
        raise ValueError('summary and current prediction metrics mismatch')
    if rid == 1 and history not in (None, [], {}):
        raise ValueError('first round cannot contain prior feedback')
    if rid == 2:
        if not isinstance(history, dict) or not isinstance(history.get('previous_result'), dict):
            raise ValueError('second round requires trusted completed feedback')
        prior = history['previous_result']
        if (prior.get('round_id') != 1 or not all(k in prior for k in
                ('operation_id', 'submission_id', 'evaluation', 'evaluation_sha256', 'decision', 'ack'))
                or not all(k in history for k in ('industrial_cost', 'model_attempts'))):
            raise ValueError('prior feedback identity incomplete')
    else:
        prior = None
    partition = 'S' if manifest.get('allowed_selection') is True else 'T'
    registry = {}

    def add(kind, values, source_identity, part=partition, round_id=rid):
        ref = 'u2e-' + _digest(source_identity)[:20]
        entry = {'partition': part, 'round_id': round_id, 'kind': kind, **deepcopy(values)}
        entry['content_sha256'] = _digest(entry)
        if ref in registry and registry[ref] != entry:
            raise ValueError('evidence identity collision')
        registry[ref] = entry
        return ref

    source = {'task_id': task_id, 'round_id': rid, 'data_sha256': manifest['sha256'],
              'prediction_sha256': released_predictions.get('sha256') if released_predictions else None,
              'parent_checkpoint_sha256': parent, 'summary_sha256': summary['summary_sha256']}
    current_ref = add('released_current', {'support': len(rows), 'status': _status(len(rows), metrics),
                         'values': {'metrics': metrics, 'label_status': labels},
                         'provenance': {'data_sha256': manifest['sha256'], 'summary_sha256': summary['summary_sha256'],
                                        'prediction_sha256': source['prediction_sha256']}}, dict(source, kind='released_current'))
    if task_id == 'A':
        class_status = None if metrics is None else [
            {'class': name, 'support': n, 'status': _status(n, f1)}
            for name, n, f1 in zip(metrics['classes'], metrics['support'], metrics['class_f1'])]
        diagnostics = {'classes': metrics, 'class_reliability': class_status,
                       'status': _status(len(rows), metrics)}
    else:
        fields = ('bearing', 'life_stage') if task_id == 'B' else ('operating_condition', 'condition')
        diagnostics = {field: _groups(task_id, rows, pred, labels, field,
                       enabled=field != 'life_stage' or manifest.get('life_stage_preregistered') is True)
                       for field in fields}
        if task_id == 'C':
            diagnostics['overestimate_tail'] = None if metrics is None else {
                'positive_error_rate': metrics['positive_error_rate'], 'positive_error_p95': metrics['positive_error_p95'], 'units': metrics['units']}
    diagnostic_ref = add('aggregate_diagnostics', {'support': len(rows), 'status': _status(len(rows), metrics), 'values': diagnostics,
                          'provenance': {'data_sha256': manifest['sha256'], 'prediction_sha256': source['prediction_sha256']}},
                         dict(source, kind='aggregate_diagnostics'))
    prior_ref = None
    if prior is not None:
        prior_ref = add('prior_feedback', dict(deepcopy(history), evaluation=deepcopy(prior['evaluation']),
                        decision=deepcopy(prior['decision'])), {'task_id': task_id, 'kind': 'prior_feedback',
                        'feedback_sha256': _digest(history)}, part='S', round_id=1)
    candidates = []
    if task_id != 'A':
        for field in fields:
            for group in diagnostics[field]['groups']:
                m = group['metrics']
                if group['status'] == 'supported' and m is not None and m['mae'] is not None:
                    candidates.append((m['mae'], field, group['value'], group['support']))
    elif metrics is not None:
        for name, count, f1 in zip(metrics['classes'], metrics['support'], metrics['class_f1']):
            if count >= MIN_SUPPORT and f1 is not None:
                candidates.append((1 - f1, 'class', name, count))
    worst = None
    if candidates:
        score, field, value, support = sorted(candidates, key=lambda x: (-x[0], x[1], x[2]))[0]
        worst = {'metadata_field': field, 'value': value,
                 'error': score, 'measure': 'one_minus_f1' if task_id == 'A' else 'mae',
                 'support': support, 'status': 'supported'}
    overview = {'task_id': task_id, 'round_id': rid, 'parent_checkpoint_sha256': parent,
                'data_sha256': manifest['sha256'], 'support': len(rows), 'label_status': labels,
                'reliability': _status(len(rows), metrics), 'current_metrics': metrics,
                'reference_metrics': summary.get('reference_supervised_metrics'),
                'previous_metrics': deepcopy(prior['evaluation']) if prior is not None else None,
                'worst_group': worst, 'budget': deepcopy(budget),
                'recent_feedback': deepcopy(history) if prior is not None else None,
                'recent_action': deepcopy(history.get('action')) if isinstance(history, dict) else None,
                'failure_state': deepcopy(history.get('failure_state')) if isinstance(history, dict) else None,
                'alerts': deepcopy(summary.get('alerts', [])), 'missing_evidence': deepcopy(summary.get('missing_evidence', [])),
                'composition': deepcopy(summary.get('strata', [])),
                'diagnostic_triggers': deepcopy(summary.get('diagnostic_triggers', {})),
                'source_refs': {'current': current_ref, 'diagnostics': diagnostic_ref, 'prior': prior_ref}}
    if (metrics is None or summary.get('reference_supervised_metrics') is None
            or len(rows) < MIN_SUPPORT or 'low_support' in overview['alerts']):
        overview['diagnostic_triggers']['labeled_error'] = None
    result = {'overview': overview, 'evidence_registry': registry, 'view_version': VERSION}
    _safe(result)
    result['payload_sha256'] = _digest(result)
    return result
