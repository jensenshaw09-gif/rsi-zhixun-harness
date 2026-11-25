"""Inspect CPU checkpoints and validate original or C residual continuation."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from .c_residual import (BASE_FORMAT, BASE_PARAMETER_COUNT, BRANCH_SHAPES, FORMAT as C_RESIDUAL_FORMAT,
                         PARAMETER_COUNT as C_RESIDUAL_PARAMETER_COUNT, RESIDUAL_METADATA,
                         validate_residual_metadata)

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


def _checkpoint_members(path):
    path = Path(path)
    limit = 16 * 1024 * 1024
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError('checkpoint must be a regular file no larger than 16 MiB')
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ValueError('checkpoint is not a valid NPZ archive') from exc
    names = {entry.filename for entry in entries}
    if (len(names) != len(entries) or len(names) > 40 or 'metadata.npy' not in names
            or sum(entry.file_size for entry in entries) > limit
            or any(entry.is_dir() or entry.flag_bits & 1 for entry in entries)):
        raise ValueError('unexpected or oversized checkpoint archive members')
    return names


def _read_metadata(data):
    metadata = data['metadata']
    if metadata.ndim != 0 or metadata.dtype.kind != 'U':
        raise ValueError('invalid checkpoint metadata array')
    meta = json.loads(str(metadata))
    if not isinstance(meta, dict) or not isinstance(meta.get('format'), str):
        raise ValueError('invalid checkpoint metadata')
    return meta


def checkpoint_metadata(path):
    _checkpoint_members(path)
    with np.load(path, allow_pickle=False) as data:
        return _read_metadata(data)


def inspect(path, task_id):
    expected = {"A": (128, 32, 6, 4326), "B": (34, 24, 1, 865), "C": (24, 32, 1, 833)}[task_id]
    members = _checkpoint_members(path)
    with np.load(path, allow_pickle=False) as data:
        meta = _read_metadata(data)
        features, hidden, outputs, count = expected
        shapes = {'w1': (features, hidden), 'b1': (hidden,), 'w2': (hidden, outputs), 'b2': (outputs,), 'mean': (features,), 'scale': (features,)}
        parameters = ('w1', 'b1', 'w2', 'b2')
        residual = task_id == 'C' and meta['format'] == C_RESIDUAL_FORMAT
        if residual:
            validate_residual_metadata(meta)
            shapes.update(BRANCH_SHAPES)
            parameters += tuple(BRANCH_SHAPES)
            count = C_RESIDUAL_PARAMETER_COUNT
        names = {*shapes, 'metadata', *(f'adam_{group}_{key}' for group in ('first', 'second') for key in parameters)}
        if {name + '.npy' for name in names} != members:
            raise ValueError('invalid checkpoint arrays')
        for name in names - {'metadata'}:
            arr = data[name]
            base = name.removeprefix('adam_first_').removeprefix('adam_second_')
            if arr.dtype != np.float64 or arr.shape != shapes[base] or not np.isfinite(arr).all() or (name == 'scale' and (arr <= 0).any()) or (name.startswith('adam_second_') and (arr < 0).any()):
                raise ValueError('invalid checkpoint tensor: ' + name)
        paths, classes = meta.get('paths'), meta.get('classes')
        if (meta['format'] != (C_RESIDUAL_FORMAT if residual else BASE_FORMAT)
                or meta.get('device') != 'cpu' or meta.get('profile') != task_id or meta.get('seed') != 42
                or meta.get('hidden') != hidden or meta.get('parameter_count') != count
                or not isinstance(paths, list) or not all(isinstance(item, str) for item in paths)
                or len(paths) != features or len(set(paths)) != features
                or meta.get('task') != ('classification' if task_id == 'A' else 'regression')
                or not isinstance(classes, list) or len(classes) != (outputs if task_id == 'A' else 0)):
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
        if residual:
            immutable.update({key: meta[key] for key in RESIDUAL_METADATA})
        return {'sha256': sha256(path), 'epochs': meta['epochs'], 'steps': meta['steps'], 'metadata': immutable, 'mean': data['mean'].copy(), 'scale': data['scale'].copy()}


def validate_lineage(parent, child, epochs, steps):
    after = child['metadata']
    if parent['metadata']['format'] == BASE_FORMAT and after['format'] == C_RESIDUAL_FORMAT:
        if after['migration_parent_sha256'] != parent['sha256'] or after['branch_birth_step'] != parent['steps']:
            raise ValueError('C residual migration parent or optimizer birth step mismatch')
        after = {key: value for key, value in after.items() if key not in RESIDUAL_METADATA}
        after.update(format=BASE_FORMAT, parameter_count=BASE_PARAMETER_COUNT)
    if (parent['metadata'] != after or not np.array_equal(parent['mean'], child['mean'])
            or not np.array_equal(parent['scale'], child['scale']) or child['epochs'] - parent['epochs'] != epochs
            or child['steps'] - parent['steps'] != steps):
        raise ValueError('checkpoint continuation lineage mismatch')
