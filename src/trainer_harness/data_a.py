"""Read-only audit of the original CPU A guide package, using only stdlib."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

ARCHIVE_SHA256 = '7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851'
CLASSES = ['Ethanol', 'Ethylene', 'Ammonia', 'Acetaldehyde', 'Acetone', 'Toluene']
FORBIDDEN = {'truerul', 'normalizedrul', 'remainingusefullife', 'rul', 'totalsnapshots', 'answer', 'target', 'label', 'sourcebatch', 'sourceindex', 'bearing', 'snapshot', 'unit', 'cycle', 'sourcesubset', 'sourcesplit', 'failuretime'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        obj = {}
        for key, val in items:
            if key in obj:
                raise ValueError('duplicate JSON key: ' + key)
            obj[key] = val
        return obj
    def bad(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError('nonfinite JSON number: ' + value)
        return parsed
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad,
                      parse_float=finite_float)


def flatten(inputs):
    paths = []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError('input nesting exceeds limit')
        if isinstance(value, dict):
            if not value:
                raise ValueError('empty input object')
            for key in sorted(value):
                if re.sub(r'[^a-z0-9]', '', key.lower()) in FORBIDDEN:
                    raise ValueError('target or metadata leakage in inputs: ' + key)
                visit(value[key], path + [('key', key)], depth + 1)
        elif isinstance(value, list):
            if not value:
                raise ValueError('empty input list')
            for i, child in enumerate(value):
                visit(child, path + [('index', i)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(',', ':')))
        else:
            raise ValueError('input must contain finite numeric features')
    if not isinstance(inputs, dict):
        raise ValueError('inputs must be an object')
    visit(inputs, [], 0)
    if not 1 <= len(paths) <= 4096:
        raise ValueError('bad feature count')
    return paths


def entity(row, profile):
    meta = row.get('meta')
    if not isinstance(meta, dict):
        raise ValueError('meta required for entity audit')
    if profile == 'A':
        value = meta.get('source_batch')
        if type(value) is not int or value < 1:
            raise ValueError('invalid batch')
        return str(value)
    if profile == 'B':
        value = meta.get('bearing')
        if not isinstance(value, str) or not value:
            raise ValueError('invalid bearing')
        return value
    if profile == 'C':
        subset, unit = meta.get('source_subset'), meta.get('unit')
        if not isinstance(subset, str) or not subset or type(unit) is not int or unit < 1:
            raise ValueError('invalid composite engine identity')
        return json.dumps([subset, unit], separators=(',', ':'))
    raise ValueError('unknown profile')


def validate_config(profile, config):
    expected = {'A': ('classification', 32), 'B': ('regression', 24), 'C': ('regression', 32)}
    if profile not in expected or (config.get('task'), config.get('hidden')) != expected[profile] or config.get('profile') != profile:
        raise ValueError('wrong profile/task/configuration')
    if profile == 'B' and (config.get('target_unit') != 'minutes' or config.get('classes') != []):
        raise ValueError('B requires dedicated minutes regression configuration')


def read_rows(path, profile, expected_paths=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError('invalid dataset file')
    rows, ids = [], set()
    expected_count = {'A': 128, 'B': 34, 'C': 24}[profile]
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            raise ValueError(f'blank line {number}')
        row = strict_json(line)
        if not isinstance(row, dict) or set(row) != {'id', 'inputs', 'answer', 'meta'}:
            raise ValueError(f'invalid row fields at {number}')
        ident = row['id']
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError(f'duplicate or invalid ID at {number}')
        ids.add(ident)
        paths = flatten(row['inputs'])
        if len(paths) != expected_count or (expected_paths is not None and paths != expected_paths):
            raise ValueError(f'feature schema mismatch at {number}')
        expected_paths = paths
        answer = row['answer']
        if profile == 'A':
            if not isinstance(answer, str) or answer not in CLASSES:
                raise ValueError('invalid class')
            index = row['meta'].get('source_index') if isinstance(row['meta'], dict) else None
            if type(index) is not int or index < 1:
                raise ValueError('invalid source index')
        elif isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer) or answer < 0:
            raise ValueError('invalid regression target')
        entity(row, profile)
        rows.append(row)
    if not rows:
        raise ValueError('empty dataset')
    return rows, expected_paths


def validate_splits(train, val, profile):
    if {r['id'] for r in train} & {r['id'] for r in val}:
        raise ValueError('sample ID overlap')
    if {entity(r, profile) for r in train} & {entity(r, profile) for r in val}:
        raise ValueError('entity overlap')
    if profile in ('B', 'C'):
        for rows in (train, val):
            groups = defaultdict(list)
            for row in rows:
                groups[entity(row, profile)].append(row)
            for group in groups.values():
                key = 'snapshot' if profile == 'B' else 'cycle'
                if profile == 'C' and any(r['meta'].get('source_split') != 'train' for r in group):
                    raise ValueError('truncated test requires external RUL')
                steps = [r['meta'].get(key) for r in group]
                if any(type(x) is not int or x < 1 for x in steps) or sorted(steps) != list(range(1, max(steps) + 1)):
                    raise ValueError('incomplete lifecycle')
                if any(r['answer'] != max(steps) - r['meta'][key] for r in group):
                    raise ValueError('incorrect lifecycle target')


def snapshot(root, archive):
    root, archive = Path(root), Path(archive)
    archive_raw = archive.read_bytes()
    if digest(archive_raw) != ARCHIVE_SHA256:
        raise ValueError('original archive hash mismatch')
    tree = {}
    for p in root.rglob('*'):
        if p.is_symlink():
            raise ValueError('symlink in extracted tree')
        if p.is_file():
            tree[p.relative_to(root).as_posix()] = digest(p.read_bytes())
    members = {}
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name in members or name.startswith('/') or '..' in Path(name).parts or '\\' in name:
                raise ValueError('unsafe or duplicate archive member')
            members[name] = digest(z.read(info))
    if members != tree:
        raise ValueError('archive and extracted tree differ bytewise')
    return {'archive_sha256': digest(archive_raw), 'members': members, 'extracted_tree': tree}


def audit(root, archive, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('output cannot be inside the source package')
    before = snapshot(root, archive)
    training = strict_json((root / 'training.json').read_text(encoding='utf-8'))
    info = strict_json((root / 'baseline-info.json').read_text(encoding='utf-8'))
    config = strict_json((root / 'baselines/configs/A.json').read_text(encoding='utf-8'))
    validate_config('A', config)
    expected_hashes = {'public/train.jsonl': training['train_sha256'], 'public/validation.jsonl': training['validation_sha256'], 'checkpoint.npz': training['checkpoint_sha256'], 'baselines/configs/A.json': training['profile_sha256']}
    expected_hashes.update({'baselines/' + name: val for name, val in training['source_sha256'].items()})
    for path, expected in expected_hashes.items():
        if 'sha256:' + before['members'][path] != expected:
            raise ValueError('historical hash mismatch: ' + path)
    if info['checkpoint_sha256'] != training['checkpoint_sha256'] or training['task'] != 'classification' or training['input_features'] != 128 or training['parameter_count'] != 4326:
        raise ValueError('inconsistent A metadata')
    train, paths = read_rows(root / 'public/train.jsonl', 'A')
    val, _ = read_rows(root / 'public/validation.jsonl', 'A', paths)
    expected_paths = [json.dumps([('key', 'features'), ('index', i)], separators=(',', ':')) for i in range(128)]
    if paths != expected_paths or (len(train), len(val)) != (445, 1244):
        raise ValueError('original feature order or row count mismatch')
    validate_splits(train, val, 'A')
    counts = {'train': dict(Counter(r['answer'] for r in train)), 'validation': dict(Counter(r['answer'] for r in val))}
    if counts['validation'].get('Toluene') != 5:
        raise ValueError('unexpected validation class support')
    registry = []
    for role, rows in [('train', train), ('validation', val)]:
        by_entity = Counter(entity(r, 'A') for r in rows)
        for ent, n in sorted(by_entity.items()):
            registry.append({'dataset_id': 'A/public/' + role, 'sha256': before['members']['public/' + role + '.jsonl'], 'source': 'cpu-a-guide-20261110-v1/public/' + role + '.jsonl', 'entity_id': ent, 'event_time': 'unknown', 'released_at': 'unknown', 'label_released_at': 'unknown', 'role': role, 'seen_by_initial_checkpoint': True if role == 'train' else 'unknown', 'observed_by_planner': 'unknown', 'allowed_train': role == 'train', 'allowed_select': role == 'validation', 'allowed_final_eval': False, 'sample_count': n})
    after = snapshot(root, archive)
    if before != after:
        raise ValueError('original changed during audit')
    sources = {'package': info['id'], 'archive_path': str(archive), 'package_root': str(root), 'upstream_source_package_sha256': info['source_package_sha256'], 'current_archive_sha256': 'sha256:' + before['archive_sha256'], 'upstream_is_distinct_identity': True, 'before': before, 'after': after, 'historical_hashes_verified': expected_hashes}
    schema = {'profile': 'A', 'task': 'classification', 'classes': CLASSES, 'input_features': 128, 'feature_paths': paths, 'feature_path_encoding': 'original data.py json encoding', 'predictor_request_fields': ['inputs', 'task (optional)'], 'excluded': ['id', 'answer', 'meta'], 'other_profiles_note': 'B=34 dedicated minutes regression, 865 parameters; C=24 cycles regression. Audited independently in their respective stages.'}
    result = {'rows': {'train': len(train), 'validation': len(val)}, 'class_counts': counts, 'sample_id_overlap': 0, 'entity_overlap': 0, 'entities': {role: sorted({entity(r, 'A') for r in rows}) for role, rows in [('train', train), ('validation', val)]}, 'evidence_grade': 'E: engineering replay', 'V': 'not established', 'target_semantics': 'A labels are mapped gas classes; no derived lifecycle target.', 'B_reference_semantics': 'N-i minutes to last observed snapshot, not a proven exact failure time.', 'C_reference_semantics': 'full train sequences T-t; truncated test endpoint uses supplied RUL, not zero.', 'source_unchanged_during_audit': True}
    output.mkdir(parents=True, exist_ok=True)
    for name, obj in [('sources.json', sources), ('schema.json', schema), ('audit.json', result)]:
        (output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (output / 'registry.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in registry), encoding='utf-8')
    (output / 'README.md').write_text('# A public data audit\n\nRun `python src/trainer_harness/data_a.py audit --package-root <original A directory> --archive <original A zip> --output-dir <directory>`. The pinned current ZIP and all extracted files are checked before and after. The upstream source package hash identifies a different package, not this ZIP. The public train set was used by the initial checkpoint; validation is a selection set with checkpoint exposure unknown. Unknown release times are not inferred. This is E engineering replay; V is not established. Only inputs may enter predictors. B and C dataset audits belong to their own stages.\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['audit'])
    parser.add_argument('--package-root', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.package_root, args.archive, args.output_dir), ensure_ascii=False))


if __name__ == '__main__':
    main()
