"""Deterministic, visible-window summaries for the inner loop.

config requires output_dir; checkpoint_info requires initial_checkpoint,
initial_checkpoint_sha256, parent_checkpoint_sha256 and prediction_phase
('pre_training' or 'post_training'). The content-addressed feature file is
canonical JSON. summary_sha256 hashes the returned object without that field.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

_CLASSES = ['Ethanol', 'Ethylene', 'Ammonia', 'Acetaldehyde', 'Acetone', 'Toluene']
_COUNTS = {'A': 128, 'B': 34, 'C': 24}
_INITIAL = {'A': 'fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757', 'B': 'c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4', 'C': '98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e'}


def canonical_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _read_manifest(manifest, task):
    if manifest.get('task_id') != task or not any(manifest.get(k) is True for k in ('allowed_train', 'allowed_selection', 'allowed_select', 'allowed_final', 'allowed_final_eval')):
        raise ValueError('manifest must identify the task and a legal visible use')
    raw = Path(manifest['path']).read_bytes()
    if _hash(raw) != manifest.get('sha256'):
        raise ValueError('dataset hash mismatch')
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if len(rows) != manifest.get('rows') or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('dataset row count or identity mismatch')
    return rows


def _value(row, path):
    value = row.get('inputs')
    try:
        for kind, key in json.loads(path):
            value = value[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            return None
        return float(value)
    except (KeyError, IndexError, TypeError, OverflowError):
        return None


def _entity(task, row):
    meta = row.get('meta') or {}
    if task == 'A':
        return str(meta['source_batch']) if meta.get('source_batch') is not None else None
    if task == 'B':
        return str(meta['bearing']) if meta.get('bearing') is not None else None
    if meta.get('source_subset') is None or meta.get('unit') is None:
        return None
    return json.dumps([meta['source_subset'], meta['unit']], ensure_ascii=False, separators=(',', ':'))


def _stats(values, mean, scale):
    valid = np.asarray([v for v in values if v is not None], dtype=np.float64)
    n = len(values)
    result = {'finite_count': len(valid), 'finite_ratio': len(valid) / n if n else None, 'missing_or_nonfinite': n - len(valid), 'min': None, 'max': None, 'mean': None, 'std': None, 'p10': None, 'p50': None, 'p90': None, 'raw_z_mean': None, 'clipped_z_mean': None, 'clip_count': 0}
    if not len(valid):
        return result
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        z = (valid - mean) / scale
        vals = [np.min(valid), np.max(valid), np.mean(valid), np.std(valid), *np.quantile(valid, [.1, .5, .9], method='linear'), np.mean(z), np.mean(np.clip(z, -10, 10))]
    for key, value in zip(('min', 'max', 'mean', 'std', 'p10', 'p50', 'p90', 'raw_z_mean', 'clipped_z_mean'), vals):
        result[key] = float(value) if np.isfinite(value) else None
    result['clip_count'] = int(np.count_nonzero(np.abs(z) > 10))
    return result


def _predictions(manifest, dataset, rows, checkpoint, task):
    if manifest is None:
        return None
    if manifest.get('status') != 'completed' or manifest.get('dataset_sha256') != dataset['sha256'] or manifest.get('checkpoint_sha256') != checkpoint:
        raise ValueError('prediction manifest binding/status mismatch')
    raw = Path(manifest['path']).read_bytes()
    if _hash(raw) != manifest.get('sha256'):
        raise ValueError('prediction hash mismatch')
    data = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if len(data) != len(rows) or manifest.get('rows') != len(rows):
        raise ValueError('prediction count mismatch')
    out = []
    for i, (entry, row) in enumerate(zip(data, rows)):
        if entry.get('request_seq') != i or entry.get('sample_id') != row['id']:
            raise ValueError('prediction sequence or identity mismatch')
        payload = entry['payload']['outputs']
        if task == 'A':
            if not isinstance(payload, list) or len(payload) != 6 or {x.get('label') for x in payload} != set(_CLASSES):
                raise ValueError('invalid class predictions')
            scores = {x['label']: x['score'] for x in payload}
            if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 or x > 1 for x in scores.values()) or not math.isclose(sum(scores.values()), 1, abs_tol=1e-6):
                raise ValueError('invalid class scores')
            out.append(max(_CLASSES, key=lambda c: scores[c]))
        else:
            value = payload['value']
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('invalid prediction value')
            out.append(float(value))
    return out


def _metrics(task, rows, pred, label_status):
    if pred is None or label_status != 'available' or not rows:
        return None
    answers = [r.get('answer') for r in rows]
    if task == 'A':
        if any(a not in _CLASSES for a in answers):
            return None
        matrix = [[sum(a == x and p == y for a, p in zip(answers, pred)) for y in _CLASSES] for x in _CLASSES]
        supports = [sum(row) for row in matrix]
        f1 = [2 * matrix[i][i] / (supports[i] + sum(row[i] for row in matrix)) if supports[i] + sum(row[i] for row in matrix) else None for i in range(6)]
        return {'classes': _CLASSES, 'confusion': matrix, 'support': supports, 'class_f1': f1, 'accuracy': sum(matrix[i][i] for i in range(6)) / len(rows)}
    if any(type(a) not in (int, float) or not math.isfinite(a) for a in answers):
        return None
    err = np.asarray(pred) - np.asarray(answers, dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        positive = err[err > 0]
        nums = [np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err)), np.mean(err > 0), np.quantile(positive, .95, method='linear') if len(positive) else np.nan]
    return dict(zip(('rmse', 'mae', 'positive_error_rate', 'positive_error_p95'), [float(x) if np.isfinite(x) else None for x in nums])) | {'units': 'minutes' if task == 'B' else 'cycles'}


def summarize(task_id, reference_manifest, current_manifest, checkpoint_info, predictions, config):
    """Summarize only the two supplied, legally visible dataset manifests."""
    if task_id not in _COUNTS:
        raise ValueError('unknown task')
    if checkpoint_info.get('prediction_phase') not in ('pre_training', 'post_training'):
        raise ValueError('prediction_phase must identify model timing')
    initial = Path(checkpoint_info['initial_checkpoint']).read_bytes()
    initial_hash = _hash(initial)
    if initial_hash != checkpoint_info.get('initial_checkpoint_sha256') or initial_hash != _INITIAL[task_id]:
        raise ValueError('initial checkpoint does not match frozen task baseline')
    with np.load(checkpoint_info['initial_checkpoint'], allow_pickle=False) as checkpoint:
        meta = json.loads(str(checkpoint['metadata']))
        paths, means, scales = meta['paths'], checkpoint['mean'].copy(), checkpoint['scale'].copy()
    if len(paths) != _COUNTS[task_id] or len(set(paths)) != len(paths) or means.shape != scales.shape or len(means) != len(paths) or not np.all(np.isfinite(means)) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError('invalid original normalization')
    reference, current = _read_manifest(reference_manifest, task_id), _read_manifest(current_manifest, task_id)
    parent = checkpoint_info['parent_checkpoint_sha256']
    if not isinstance(parent, str) or len(parent) != 64 or any(c not in '0123456789abcdef' for c in parent):
        raise ValueError('invalid parent checkpoint hash')
    ref_pred = _predictions(predictions.get('reference'), reference_manifest, reference, parent, task_id)
    cur_pred = _predictions(predictions.get('current'), current_manifest, current, parent, task_id)
    ref_label, cur_label = reference_manifest.get('label_status', 'unavailable'), current_manifest.get('label_status', 'unavailable')
    ref_metrics, cur_metrics = _metrics(task_id, reference, ref_pred, ref_label), _metrics(task_id, current, cur_pred, cur_label)
    floor = 1e-12
    features = []
    for path, mean, scale in zip(paths, means, scales):
        r = _stats([_value(row, path) for row in reference], mean, scale)
        c = _stats([_value(row, path) for row in current], mean, scale)
        delta = None if r['raw_z_mean'] is None or c['raw_z_mean'] is None else c['raw_z_mean'] - r['raw_z_mean']
        if delta is not None and not math.isfinite(delta):
            delta = None
        features.append({'path': path, 'reference': r, 'current': c, 'delta_z': delta, 'constant_reference': r['std'] is not None and r['std'] < floor, 'reference_std_floor': floor, 'reference_std_denominator': max(r['std'], floor) if r['std'] is not None else None})
    ranked = sorted((x for x in features if x['delta_z'] is not None), key=lambda x: (-abs(x['delta_z']), x['path']))[:8]
    def composition(rows):
        counts = {}
        for row in rows:
            key = _entity(task_id, row)
            if key is not None:
                counts[key] = counts.get(key, 0) + 1
        return counts
    rc, cc = composition(reference), composition(current)
    strata = []
    for key in sorted(set(rc) | set(cc)):
        strata.append({'entity': key, 'reference_count': rc.get(key, 0), 'current_count': cc.get(key, 0), 'reference_fraction': rc.get(key, 0) / len(reference) if reference else None, 'current_fraction': cc.get(key, 0) / len(current) if current else None, 'matched_reference': key in rc})
    # Only metadata visible in the supplied rows may form strata. Feature-level
    # stratum means are stored externally to keep the returned summary bounded.
    grouped_features = []
    if task_id in ('B', 'C'):
        def groups(rows):
            result = {}
            for row in rows:
                meta = row.get('meta') or {}
                entity = _entity(task_id, row)
                if entity is not None:
                    result.setdefault(('entity', entity), []).append(row)
                condition = meta.get('operating_condition', meta.get('condition'))
                if isinstance(condition, (str, int)) and not isinstance(condition, bool):
                    result.setdefault(('condition', str(condition)), []).append(row)
            return result
        rg, cg = groups(reference), groups(current)
        for kind, key in sorted(set(rg) | set(cg)):
            rr, cr = rg.get((kind, key), []), cg.get((kind, key), [])
            grouped_features.append({'kind': kind, 'value': key, 'reference_count': len(rr), 'current_count': len(cr), 'features': [{'path': path, 'reference': _stats([_value(row, path) for row in rr], mean, scale), 'current': _stats([_value(row, path) for row in cr], mean, scale)} for path, mean, scale in zip(paths, means, scales)]})
            if kind == 'condition':
                strata.append({'kind': kind, 'value': key, 'reference_count': len(rr), 'current_count': len(cr), 'matched_reference': bool(rr)})
    feature_bytes = canonical_bytes({'schema_version': 1, 'task': task_id, 'features': features, 'strata': grouped_features})
    digest = _hash(feature_bytes)
    outdir = Path(config['output_dir'])
    outdir.mkdir(parents=True, exist_ok=True)
    feature_path = outdir / ('features-' + digest + '.json')
    if feature_path.exists() and feature_path.read_bytes() != feature_bytes:
        raise ValueError('content-addressed feature file collision')
    if not feature_path.exists():
        feature_path.write_bytes(feature_bytes)
    alerts, missing = [], []
    if not current:
        alerts.append('no_new_data')
    if len(current) < 30 or len(reference) < 30:
        alerts.append('low_support')
    if task_id in ('B', 'C') and current and (not rc or not cc or any(key not in rc for key in cc) or any(abs(cc.get(key, 0) / len(current) - rc.get(key, 0) / len(reference)) > 1e-12 for key in set(rc) | set(cc))):
        alerts.append('composition_confounded')
    if cur_label != 'available':
        cur_label = 'unavailable'
        cur_metrics = None
        missing.append('current_labels_unavailable')
    elif cur_metrics is None:
        missing.append('current_supervised_metrics_unavailable')
    if ref_metrics is None:
        missing.append('reference_supervised_metrics_unavailable')
    if ref_pred is None or cur_pred is None:
        missing.append('matching_predictions_unavailable')
    eligible = len(reference) >= 30 and len(current) >= 30
    comparable = [f for f in features if f['delta_z'] is not None and f['reference']['finite_count'] >= 30 and f['current']['finite_count'] >= 30]
    # Only features with at least 30 finite observations in each window can trigger.
    feature_trigger = eligible and sum(abs(f['delta_z']) > .5 for f in comparable) / len(paths) >= .1
    error_trigger = False
    if eligible and checkpoint_info['prediction_phase'] == 'pre_training' and ref_metrics and cur_metrics:
        if task_id == 'A':
            old, new = 1 - ref_metrics['accuracy'], 1 - cur_metrics['accuracy']
        else:
            old, new = ref_metrics['rmse'], cur_metrics['rmse']
        error_trigger = old is not None and new is not None and old > 0 and new >= 1.1 * old
    if feature_trigger or error_trigger:
        alerts.append('needs_diagnosis')
    prediction_stats = None
    if cur_pred is not None and current:
        if task_id == 'A':
            prediction_stats = {'class_proportions': {c: cur_pred.count(c) / len(cur_pred) for c in _CLASSES}}
        else:
            with np.errstate(over='ignore', invalid='ignore'):
                nums = [np.mean(cur_pred), *np.quantile(cur_pred, [.1, .5, .9], method='linear')]
            prediction_stats = dict(zip(('mean', 'p10', 'p50', 'p90'), [float(x) if np.isfinite(x) else None for x in nums]))
    class_prior = None
    if task_id == 'A' and cur_label == 'available' and current and all(r.get('answer') in _CLASSES for r in current):
        class_prior = {c: sum(r['answer'] == c for r in current) / len(current) for c in _CLASSES}
    result = {'schema_version': 1, 'task': task_id, 'reference_manifest': reference_manifest, 'current_manifest': current_manifest, 'sample_count': len(current), 'entity_count': len(cc), 'label_status': cur_label, 'feature_stats': {'path': str(feature_path), 'sha256': digest, 'count': len(features), 'top_changes': ranked, 'quantile_method': 'linear', 'normalization_checkpoint_sha256': initial_hash}, 'prediction_stats': prediction_stats, 'class_prior': class_prior, 'supervised_metrics': cur_metrics, 'reference_supervised_metrics': ref_metrics, 'prediction_checkpoint_sha256': parent, 'prediction_phase': checkpoint_info['prediction_phase'], 'strata': strata, 'alerts': alerts, 'missing_evidence': missing, 'diagnostic_triggers': {'feature_shift': bool(feature_trigger), 'labeled_error': bool(error_trigger)}}
    result['summary_sha256'] = _hash(canonical_bytes(result))
    return result
