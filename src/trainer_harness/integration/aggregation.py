"""Aggregate independently evaluated round metrics without inventing results."""
from __future__ import annotations

import math

from trainer_harness.evaluation.api import CLASSES


def aggregate(task_id, rounds):
    """Return equal-round and pooled metrics and started-round failure counts.

    Each entry must include the actual selected MetricBundle (or None) and an
    explicit failed boolean.  Missing bundles are counted and never replaced by
    zeros.  An incomplete aggregate is marked as such rather than extrapolated.
    """
    if task_id not in ('A', 'B', 'C') or not isinstance(rounds, list):
        raise ValueError('task and round list required')
    if any(not isinstance(r, dict) or type(r.get('failed')) is not bool for r in rounds):
        raise ValueError('each started round needs an explicit failure flag')
    bundles = [r.get('selected') for r in rounds]
    valid = [b for b in bundles if isinstance(b, dict) and b.get('task_id') == task_id
             and b.get('status') == 'ok' and type(b.get('rows')) is int and b['rows'] > 0]
    result = {'task_id': task_id, 'started_rounds': len(rounds),
              'failed_rounds': sum(r['failed'] for r in rounds),
              'failed_denominator': len(rounds), 'missing_round_metrics': len(rounds) - len(valid),
              'complete': bool(rounds) and len(valid) == len(rounds),
              'equal_round': None, 'pooled': None, 'worst_stage': None}
    if not valid:
        return result
    metrics = [b['metrics'] for b in valid]
    fields = ('macro_f1', 'accuracy') if task_id == 'A' else (
        ('rmse', 'mae', 'overestimate_rate') if task_id == 'C' else ('rmse', 'mae'))
    for m in metrics:
        if any(isinstance(m.get(k), bool) or not isinstance(m.get(k), (int, float))
               or not math.isfinite(m[k]) for k in fields):
            raise ValueError('invalid metric in evaluated bundle')
    result['equal_round'] = {k: sum(m[k] for m in metrics) / len(metrics) for k in fields}
    result['worst_stage'] = {k: (min(m[k] for m in metrics) if task_id == 'A'
                                 else max(m[k] for m in metrics)) for k in fields}
    total = sum(b['rows'] for b in valid)
    if task_id == 'A':
        confusion = [[0] * len(CLASSES) for _ in CLASSES]
        for b in valid:
            matrix = b['metrics'].get('confusion')
            if (not isinstance(matrix, list) or len(matrix) != len(CLASSES)
                    or any(not isinstance(row, list) or len(row) != len(CLASSES)
                           or any(type(x) is not int or x < 0 for x in row) for row in matrix)
                    or sum(map(sum, matrix)) != b['rows']):
                raise ValueError('invalid confusion matrix')
            for i, row in enumerate(matrix):
                for j, count in enumerate(row):
                    confusion[i][j] += count
        f1 = {}
        for i, label in enumerate(CLASSES):
            denominator = sum(confusion[i]) + sum(row[i] for row in confusion)
            f1[label] = 2 * confusion[i][i] / denominator if denominator else 0.0
        result['pooled'] = {'macro_f1': sum(f1.values()) / len(CLASSES),
                            'accuracy': sum(confusion[i][i] for i in range(len(CLASSES))) / total,
                            'class_f1': f1, 'confusion': confusion,
                            'support': {label: sum(confusion[i]) for i, label in enumerate(CLASSES)}}
    else:
        result['pooled'] = {'rmse': math.sqrt(sum(b['rows'] * b['metrics']['rmse'] ** 2 for b in valid) / total),
                            'mae': sum(b['rows'] * b['metrics']['mae'] for b in valid) / total}
        if task_id == 'C':
            result['pooled']['overestimate_rate'] = sum(
                b['rows'] * b['metrics']['overestimate_rate'] for b in valid) / total
    result['pooled']['rows'] = total
    return result
