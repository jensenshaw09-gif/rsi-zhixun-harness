"""Build and validate the frozen, canonical RunManifest v1.

Unavailable values are represented as {"value": null, "reason": "..."}; a
nonempty descriptive string or JSON value can be supplied when known. The
builder does not inspect future batches or infer remote model revisions.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from ._common import canonical, digest

_HEX = re.compile(r"^[0-9a-f]{64}$")
_GROUPS = {
    "environment": ("code", "oci_digest", "python", "numpy", "blas", "lock_sha256", "os", "architecture"),
    "industrial": ("tasks",),
    "policy": ("policy_bundle", "tools", "summary_schema", "gate_config", "budget_config", "platform_adapter"),
    "experience": ("snapshot", "retrieval_config", "allowed_versions", "max_entries"),
    "data": ("evidence_level", "partitions", "release_protocol", "ordering", "time_constraints"),
    "trainer": ("provider", "endpoint", "model_id", "model_revision", "adapter", "sampler", "template", "tokenizer", "temperature", "top_p", "max_tokens", "request_seed", "timeout_retry"),
    "evaluation": ("metrics", "failure_aggregation", "comparison", "seeds", "stop_rule", "final_sealing"),
    "runtime": ("task_ids", "quotas", "started_at", "capabilities", "unknowns"),
}
_TASK = ("pack_sha256", "input_schema", "initial_checkpoint_sha256", "scaling", "seed")
_VERSIONS = ("industrial", "trainer", "harness", "experience")
_SECRET_KEYS = {"api_key", "apikey", "access_token", "password", "secret", "authorization"}


def _unknown_or_value(value, where):
    if value is None or value == "" or value == {}:
        raise ValueError(f"{where}: provide a value or explicit unknown with reason")
    if isinstance(value, dict) and value.get("value", object()) is None:
        if not isinstance(value.get("reason"), str) or not value["reason"].strip():
            raise ValueError(f"{where}: unknown requires reason")
    if isinstance(value, list) and not value:
        raise ValueError(f"{where}: empty list is not an explicit unknown")


def _secrets(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in _SECRET_KEYS:
                raise ValueError("credential values must not be included in RunManifest")
            _secrets(item)
    elif isinstance(value, list):
        for item in value:
            _secrets(item)


def _sha_or_unknown(value, where):
    _unknown_or_value(value, where)
    if not (isinstance(value, str) and _HEX.fullmatch(value)) and not (
        isinstance(value, dict) and value.get("value", object()) is None
    ):
        raise ValueError(f"{where}: expected lowercase SHA-256 or explicit unknown")


def _reference(value, where):
    _unknown_or_value(value, where)
    if isinstance(value, dict) and value.get('value', object()) is None:
        return
    if not isinstance(value, dict):
        raise ValueError(f'{where}: version and sha256 reference required')
    if not isinstance(value.get('version'), str) or not value['version'].strip():
        raise ValueError(f'{where}: version required')
    _sha_or_unknown(value.get('sha256'), where + '.sha256')


def validate_run_manifest(manifest: dict) -> dict:
    """Return a detached validated dict; raise on malformed or altered content."""
    if not isinstance(manifest, dict):
        raise ValueError("RunManifest must be a dict")
    # Canonicalization rejects nonfinite values and values outside JSON.
    value = json.loads(canonical(manifest))
    _secrets(value)
    if value.get("schema_version") != 1 or isinstance(value.get("schema_version"), bool):
        raise ValueError("RunManifest schema_version must be 1")
    if not isinstance(value.get("run_id"), str) or not value["run_id"].strip():
        raise ValueError("run_id required")
    axes = value.get("versions")
    if not isinstance(axes, dict):
        raise ValueError("four version axes required")
    for key in _VERSIONS:
        _reference(axes.get(key), "versions." + key)
    for group, fields in _GROUPS.items():
        data = value.get(group)
        if not isinstance(data, dict):
            raise ValueError(f"{group} must be a dict")
        for field in fields:
            _unknown_or_value(data.get(field), f"{group}.{field}")
    for key in _GROUPS['policy']:
        _reference(value['policy'][key], 'policy.' + key)
    _reference(value['environment']['code'], 'environment.code')
    _reference(value['experience']['snapshot'], 'experience.snapshot')
    tasks = value["industrial"]["tasks"]
    if not isinstance(tasks, dict) or not tasks or not set(tasks).issubset({"A", "B", "C"}):
        raise ValueError("industrial.tasks must identify A/B/C tasks")
    for task, info in tasks.items():
        if not isinstance(info, dict):
            raise ValueError(f"industrial.tasks.{task} must be a dict")
        for field in _TASK:
            _unknown_or_value(info.get(field), f"industrial.tasks.{task}.{field}")
        for field in ("pack_sha256", "initial_checkpoint_sha256"):
            _sha_or_unknown(info[field], f"industrial.tasks.{task}.{field}")
        if info["seed"] != 42:
            raise ValueError("industrial seed must remain 42")
    _sha_or_unknown(value["environment"]["lock_sha256"], "environment.lock_sha256")
    ids = value["runtime"]["task_ids"]
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or set(ids) != set(tasks):
        raise ValueError("runtime.task_ids must match industrial task identities")
    if value["data"]["evidence_level"] not in ("E", "V"):
        raise ValueError("data.evidence_level must be E or V")
    try:
        when = datetime.fromisoformat(value["runtime"]["started_at"].replace("Z", "+00:00"))
        if when.utcoffset() is None:
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        raise ValueError("runtime.started_at must be timezone-aware") from None
    reproduction = value.get("reproduction")
    if not isinstance(reproduction, dict):
        raise ValueError("reproduction modes required")
    for key in ("fixed_response_replay", "live_repeat"):
        _unknown_or_value(reproduction.get(key), "reproduction." + key)
    body = dict(value)
    claimed = body.pop("manifest_sha256", None)
    if not isinstance(claimed, str) or claimed != digest(body):
        raise ValueError("RunManifest hash mismatch")
    return value


def build_run_manifest(spec: dict) -> dict:
    """Freeze caller-supplied values without filling in unavailable facts."""
    if not isinstance(spec, dict) or "manifest_sha256" in spec:
        raise ValueError("spec must be a dict without manifest_sha256")
    body = json.loads(canonical(spec))
    body["manifest_sha256"] = digest(body)
    return validate_run_manifest(body)
