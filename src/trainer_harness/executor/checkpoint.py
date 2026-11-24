"""Inspect original CPU checkpoints and validate continuation lineage."""
import hashlib
import json
from pathlib import Path

import numpy as np

BASELINES = {
    "A": "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757",
    "B": "c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4",
    "C": "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect(path, task_id):
    expected = {"A": (128, 32, 6, 4326), "B": (34, 24, 1, 865), "C": (24, 32, 1, 833)}[task_id]
    with np.load(path, allow_pickle=False) as data:
        names = {'w1', 'b1', 'w2', 'b2', 'mean', 'scale', 'metadata'} | {f'adam_{group}_{p}' for group in ('first', 'second') for p in ('w1', 'b1', 'w2', 'b2')}
        if set(data.files) != names:
            raise ValueError('invalid checkpoint arrays')
        meta = json.loads(str(data['metadata']))
        features, hidden, outputs, count = expected
        shapes = {'w1': (features, hidden), 'b1': (hidden,), 'w2': (hidden, outputs), 'b2': (outputs,), 'mean': (features,), 'scale': (features,)}
        for name in names - {'metadata'}:
            arr = data[name]
            base = name.removeprefix('adam_first_').removeprefix('adam_second_')
            if arr.dtype != np.float64 or arr.shape != shapes[base] or not np.isfinite(arr).all() or (name == 'scale' and (arr <= 0).any()) or (name.startswith('adam_second_') and (arr < 0).any()):
                raise ValueError('invalid checkpoint tensor: ' + name)
        if (meta.get('format') != 'contest.cpu-mlp.v1' or meta.get('device') != 'cpu' or meta.get('profile') != task_id or meta.get('seed') != 42 or meta.get('hidden') != hidden or meta.get('parameter_count') != count or len(meta.get('paths', [])) != features or len(set(meta['paths'])) != features or meta.get('task') != ('classification' if task_id == 'A' else 'regression') or len(meta.get('classes', [])) != (outputs if task_id == 'A' else 0)):
            raise ValueError('checkpoint metadata mismatch')
        for key in ('epochs', 'steps'):
            if type(meta.get(key)) is not int or meta[key] < 0:
                raise ValueError('invalid checkpoint counter')
        for key in ('learning_rate', 'target_mean', 'target_scale'):
            if isinstance(meta.get(key), bool) or not isinstance(meta.get(key), (float, int)) or not np.isfinite(meta[key]):
                raise ValueError('invalid checkpoint numeric state')
        if meta['target_scale'] <= 0 or not 0 < meta['learning_rate'] <= 1:
            raise ValueError('invalid checkpoint scaling')
        immutable = {k: meta.get(k) for k in ('format', 'device', 'profile', 'task', 'paths', 'classes', 'hidden', 'seed', 'parameter_count', 'target_mean', 'target_scale', 'target_unit')}
        return {'sha256': sha256(path), 'epochs': meta['epochs'], 'steps': meta['steps'], 'metadata': immutable, 'mean': data['mean'].copy(), 'scale': data['scale'].copy()}


def validate_lineage(parent, child, epochs, steps):
    if (parent['metadata'] != child['metadata'] or not np.array_equal(parent['mean'], child['mean']) or not np.array_equal(parent['scale'], child['scale']) or child['epochs'] - parent['epochs'] != epochs or child['steps'] - parent['steps'] != steps):
        raise ValueError('checkpoint continuation lineage mismatch')
