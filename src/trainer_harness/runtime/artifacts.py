"""Filesystem publication; registration and selection remain separate transactions."""
from __future__ import annotations
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(candidate_dir: str, manifest: dict) -> dict:
    """Validate every regular file against an explicit path, size and SHA256."""
    root = Path(candidate_dir).resolve(strict=True)
    if not root.is_dir() or manifest.get('schema_version') != 1:
        raise ValueError('invalid candidate directory or manifest version')
    entries = manifest.get('files')
    if not isinstance(entries, list) or not entries:
        raise ValueError('manifest requires a nonempty files list')
    expected = set()
    for item in entries:
        rel = Path(item['path'])
        if rel.is_absolute() or rel.drive or not rel.parts or any(p in ('..', '.') for p in rel.parts):
            raise ValueError('unsafe artifact path')
        name = rel.as_posix()
        if name == '.publication.json':
            raise ValueError('reserved publication descriptor')
        if name in expected:
            raise ValueError('duplicate artifact path')
        expected.add(name)
        path = root / rel
        if any(root.joinpath(*rel.parts[:i]).is_symlink() for i in range(1, len(rel.parts) + 1)):
            raise ValueError('symbolic links are not supported')
        if not path.is_file() or path.stat().st_size != item['bytes'] or file_sha256(path) != item['sha256']:
            raise ValueError('artifact missing or content mismatch: ' + name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    descriptor = root / '.publication.json'
    if descriptor.exists():
        if descriptor.is_symlink() or descriptor.read_bytes() != canonical(manifest):
            raise ValueError('publication descriptor mismatch')
        actual.remove('.publication.json')
    if actual != expected or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('candidate contents differ from manifest')
    return {'schema_version': 1, 'manifest_sha256': hashlib.sha256(canonical(manifest)).hexdigest(), 'files': len(expected)}


def _sync_dir(path):
    if os.name == 'nt':
        return {'supported': False, 'reason': 'directory fsync is unavailable through this Windows implementation'}
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return {'supported': True, 'reason': None}


def _rename_noreplace(source, target):
    if os.name == 'nt':
        os.rename(source, target)
        return
    if sys.platform.startswith('linux'):
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, 'renameat2', None)
        if fn is None:
            raise NotImplementedError('atomic no-replace rename unavailable')
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        if fn(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), str(target))
        return
    raise NotImplementedError('atomic no-replace rename unavailable on this platform')


def publish(candidate_dir: str, output_root: str, manifest: dict) -> dict:
    source = Path(candidate_dir).resolve(strict=True)
    root = Path(output_root).resolve(strict=True)
    if not root.is_dir() or source == root or source in root.parents:
        raise ValueError('staging directory must be separate from publication root')
    checked = validate(str(source), manifest)
    if source.stat().st_dev != root.stat().st_dev:
        raise ValueError('cross-filesystem publication is not atomic')
    target = root / checked['manifest_sha256']
    if target.exists():
        raise FileExistsError('immutable publication already exists')
    descriptor = source / '.publication.json'
    if not descriptor.exists():
        with descriptor.open('xb') as stream:
            stream.write(canonical(manifest))
            stream.flush()
            os.fsync(stream.fileno())
    for item in manifest['files']:
        with (source / item['path']).open('r+b') as stream:
            os.fsync(stream.fileno())
    validate(str(source), manifest)
    directories = sorted((p for p in source.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True)
    capabilities = [_sync_dir(p) for p in directories + [source]]
    _rename_noreplace(source, target)
    capabilities.append(_sync_dir(root))
    return {'schema_version': 1, 'path': str(target), **checked, 'directory_fsync': capabilities[-1],
            'all_directory_fsync_supported': all(x['supported'] for x in capabilities), 'database_registered': False, 'descriptor_path': str(target / '.publication.json')}



