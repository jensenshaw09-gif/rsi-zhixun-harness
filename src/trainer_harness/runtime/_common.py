"""Canonical JSON helpers shared by runtime components."""
import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def stable_id(prefix, value):
    return prefix + '-' + digest(value)
