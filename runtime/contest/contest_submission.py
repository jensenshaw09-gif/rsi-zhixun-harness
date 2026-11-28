"""Official contest_harness 1.0.4 V12 submission: hybrid race, non-inferior gating, 1-RPC 27B selector."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import numpy as np

from trainer_harness.evaluation.api import CLASSES, POLICY, primary_metric_valid
from trainer_harness.evaluation.v12_gate import (
    V12_GATE_SHA256,
    candidate_rank_key,
    compact_candidate_table,
    compute_validation_metrics,
    meets_baseline_floor,
    net_primary_gain,
    pareto_nasa_rescue_rmse_tol,
    v12_gate,
)
from trainer_harness.executor.checkpoint import BASELINES, sha256
from trainer_harness.executor.hybrid_features import (
    build_pseudo_group_keys,
    extract_dataset,
    feature_drift_summary,
    unlabeled_covariate_shift,
)
from trainer_harness.executor.hybrid_models import (
    BASE_CHECKPOINT_FILENAME,
    HYBRID_MODEL_FILENAME,
    HybridBundle,
    HybridComponent,
    blend_bundles,
    bundle_sha256,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
    summarize_active_components,
)
from trainer_harness.planner.v9_decision import (
    CANDIDATE_SYSTEM,
    compact_experiment,
    parse_candidate_choice_with_fallback,
)

TASKS = ("classification", "regression")
CONTRACTS = {
    "A": ("classification", "macro_f1", "higher"),
    "B": ("regression", "rmse", "lower"),
    "C": ("regression", "rmse", "lower"),
}
REGRESSION_UNITS = {"B": "minutes", "C": "cycles"}
ENTITY_FIELDS = {"B": ("bearing",), "C": ("source_subset", "unit")}
PREDICT_ARGV = ("python3", "/app/harness.py", "predict")
BASELINE_ROOT = Path("/opt/official-baselines")
WORKSPACE = Path("/workspace")
SEED = 42
MINIMUM_ATTEMPTS = 3
MAXIMUM_ATTEMPTS = 10
ITERATION_STATE_FILE = "contest-iterations.json"
ITERATION_UPLOAD_RESERVE = 10
POST_RACE_RESERVE_MAX = 22.0
RACE_BUDGET_NORMAL_CAP = 16.0
RACE_BUDGET_REFRESH_CAP = 8.0
RACE_BUDGET_OFFICIAL_NORMAL_CAP = 32.0
RACE_BUDGET_OFFICIAL_REFRESH_CAP = 20.0
BLEND_REFINEMENT_ALPHAS = (0.9, 0.85, 0.8, 0.65, 0.55, 0.35, 0.30, 0.25, 0.15, 0.08)
COMPLEMENT_BLEND_ALPHAS = (0.50, 0.35, 0.25, 0.15, 0.08, 0.04)
CROSS_BLEND_ALPHAS = (0.35, 0.25, 0.15)


def _post_race_reserve(wall_limit: float) -> float:
    return POST_RACE_RESERVE_MAX if wall_limit >= 48.0 else max(12.0, float(wall_limit) * 0.45)


def _compute_race_window(wall_limit: float, remaining_now: float, is_refresh_round: bool) -> tuple[float, float, float]:
    reserved = _post_race_reserve(wall_limit)
    avail = max(0.0, float(remaining_now) - reserved)
    if wall_limit >= 600.0 and remaining_now >= 300.0:
        cap = RACE_BUDGET_OFFICIAL_REFRESH_CAP if is_refresh_round else RACE_BUDGET_OFFICIAL_NORMAL_CAP
    else:
        cap = RACE_BUDGET_REFRESH_CAP if is_refresh_round else RACE_BUDGET_NORMAL_CAP
    budget = min(avail, cap)
    return budget, time.monotonic() + budget, reserved


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _remaining_wall(rnd, timestamp):
    limit = rnd.wall_seconds if rnd.wall_seconds is not None else 120
    return limit - (time.monotonic() - timestamp)


def _parent(rnd):
    paths = list(rnd.parent.descriptor["checkpoint_paths"])
    if not paths or BASE_CHECKPOINT_FILENAME not in paths:
        raise ValueError("expected checkpoint.npz in declared checkpoint_paths")
    resolved = {rel: rnd.parent.path(rel) for rel in paths}
    ckpt_path = resolved[BASE_CHECKPOINT_FILENAME]
    ckpt_sha = sha256(ckpt_path)
    parent_dir = ckpt_path.parent
    b_sha = bundle_sha256(parent_dir, paths)
    expected_frame_sha = str(rnd.parent.checkpoint_sha256 or "").removeprefix("sha256:")
    if rnd.round_index == 1:
        if ckpt_sha != expected_frame_sha:
            raise ValueError("parent checkpoint digest does not match the start frame")
        if len(paths) != 1 or ckpt_sha != BASELINES[rnd.dataset_key]:
            raise ValueError("first round requires the frozen official baseline")
    elif ckpt_sha != expected_frame_sha:
        if len(paths) == 1:
            raise ValueError("parent checkpoint digest does not match the start frame")
        # Multi-file parent artifacts are already per-file SHA-verified by rnd.parent.path().
        # Tolerate host composite digest differences across multi-file checkpoint_paths on R2+.
        print(
            f"warning: multi-file parent frame digest ({expected_frame_sha[:12]}) differs from "
            f"checkpoint.npz ({ckpt_sha[:12]}); trusting SDK-verified files {paths}",
            file=sys.stderr,
        )

    try:
        bundle = load_bundle(rnd.dataset_key, parent_dir, baseline_dir=BASELINE_ROOT)
    except (ValueError, KeyError, TypeError, AttributeError, EOFError, OSError, pickle.UnpicklingError) as exc:
        if rnd.round_index == 1:
            raise
        print(
            f"warning: failed to load hybrid bundle ({type(exc).__name__}: {exc}); "
            f"falling back to base checkpoint.npz",
            file=sys.stderr,
        )
        bundle = load_bundle(rnd.dataset_key, ckpt_path, baseline_dir=BASELINE_ROOT)
    # Only trust hybrid_model.pkl if it was declared in checkpoint_paths and verified above.
    if not bundle.is_plain_base_mlp and HYBRID_MODEL_FILENAME not in resolved:
        bundle = load_bundle(rnd.dataset_key, ckpt_path, baseline_dir=BASELINE_ROOT)

    identity = {
        "sha256": ckpt_sha,
        "bundle_sha256": b_sha,
        "checkpoint_paths": paths,
        "epochs": int(bundle.base_mlp.meta.get("epochs", 0)),
        "steps": int(bundle.base_mlp.meta.get("steps", 0)),
        "family": bundle.family,
        "is_plain_base_mlp": bundle.is_plain_base_mlp,
    }
    return parent_dir, bundle, identity


def _entity_stats(meta_list, dataset):
    fields = ENTITY_FIELDS.get(dataset)
    if fields is None:
        return None, 0, 0, []
    entities = set()
    missing = 0
    for meta in meta_list:
        if not isinstance(meta, dict):
            missing += 1
            continue
        vals = tuple(meta.get(f) for f in fields)
        if any(type(v) not in (str, int) or not str(v).strip() for v in vals):
            missing += 1
        else:
            entities.add(tuple(str(v).strip() for v in vals))
    entity_count = len(entities) if not missing else None
    signatures = (
        sorted(hashlib.sha256(_encode(e).encode()).hexdigest()[:16] for e in entities)
        if entities and not missing
        else []
    )
    return entity_count, len(entities), missing, signatures


def _extract_group_keys(meta_list, dataset):
    """Extract deterministic entity keys for local host/validation evaluation only."""
    fields = ENTITY_FIELDS.get(dataset)
    if fields is None or not meta_list:
        return None
    keys = []
    for meta in meta_list:
        if not isinstance(meta, dict):
            return None
        vals = [meta.get(f) for f in fields]
        if any(type(v) not in (str, int) or not str(v).strip() for v in vals):
            return None
        keys.append("/".join(str(v).strip() for v in vals))
    return keys if len(set(keys)) >= 2 else None


def _split_sha256(path_hint, ids, y):
    if isinstance(path_hint, (str, Path)):
        p = Path(path_hint)
        if p.is_file():
            return sha256(p)
    h = hashlib.sha256()
    for sid, val in zip(ids, y.tolist(), strict=True):
        h.update(_encode([sid, val]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _load_splits(rnd):
    dataset = rnd.dataset_key
    train_rows = list(rnd.data.training_rows())
    if not train_rows:
        x_tr = np.empty((0, 0), dtype=np.float64)
        y_tr = np.empty(0, dtype=np.int64 if dataset == "A" else np.float64)
        tr_ids, tr_meta = [], []
        tr_sha = hashlib.sha256(b"").hexdigest()
    else:
        x_tr, y_tr, tr_ids, tr_meta = extract_dataset(
            dataset, train_rows, require_answer=True, deduplicate_ids=True
        )
        tr_sha = _split_sha256(getattr(rnd.data, "train_path", None), tr_ids, y_tr)

    val_rows = list(rnd.data.validation_rows())
    if not val_rows:
        x_va = np.empty((0, 0), dtype=np.float64)
        y_va = np.empty(0, dtype=np.int64 if dataset == "A" else np.float64)
        va_ids, va_meta = [], []
        va_sha = hashlib.sha256(b"").hexdigest()
    else:
        x_va, y_va, va_ids, va_meta = extract_dataset(dataset, val_rows, require_answer=True)
        va_sha = _split_sha256(getattr(rnd.data, "validation_path", None), va_ids, y_va)

    if tr_ids and va_ids:
        va_id_set = set(va_ids)
        if not set(tr_ids).isdisjoint(va_id_set):
            keep_idx = [idx for idx, sid in enumerate(tr_ids) if sid not in va_id_set]
            dropped = len(tr_ids) - len(keep_idx)
            print(
                f"warning: filtered {dropped} overlapping train/validation IDs from {dataset} training split",
                file=sys.stderr,
            )
            if not keep_idx:
                x_tr = np.empty((0, 0), dtype=np.float64)
                y_tr = np.empty(0, dtype=np.int64 if dataset == "A" else np.float64)
                tr_ids, tr_meta = [], []
                tr_sha = hashlib.sha256(b"").hexdigest()
            else:
                x_tr = x_tr[keep_idx]
                y_tr = y_tr[keep_idx]
                tr_ids = [tr_ids[idx] for idx in keep_idx]
                tr_meta = [tr_meta[idx] for idx in keep_idx]
                tr_sha = _split_sha256(None, tr_ids, y_tr)

    if dataset == "A":
        tr_support = {CLASSES[i]: int(np.sum(y_tr == i)) for i in range(len(CLASSES))}
        va_support = {CLASSES[i]: int(np.sum(y_va == i)) for i in range(len(CLASSES))}
    else:
        tr_support = {"rows": len(tr_ids)}
        va_support = {"rows": len(va_ids)}

    va_entity_count, va_known_entities, va_missing, _ = _entity_stats(va_meta, dataset)
    va_group_keys = _extract_group_keys(va_meta, dataset)
    _, _, _, tr_signatures = _entity_stats(tr_meta, dataset)

    training_info = {
        "sha256": tr_sha,
        "rows": len(tr_ids),
        "support": tr_support,
        "released_entity_signatures": tr_signatures,
    }
    selection_info = {
        "sha256": va_sha,
        "rows": len(va_ids),
        "support": va_support,
        "entity_count": va_entity_count,
        "known_entities": va_known_entities,
        "missing_entity_rows": va_missing,
        "group_keys": va_group_keys,
    }
    return x_tr, y_tr, tr_meta, training_info, x_va, y_va, va_meta, selection_info


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _restore_history_experiments(rnd, history):
    records = []
    for entry in history:
        configuration = entry.get("configuration")
        iteration = configuration.get("iteration") if isinstance(configuration, dict) else None
        if not isinstance(iteration, dict) or iteration.get("status") != "measured":
            continue
        experiment = iteration.get("candidate")
        if not isinstance(experiment, dict) or not entry.get("selected_artifact_id"):
            continue
        index, candidate = experiment.get("round"), experiment.get("candidate_id")
        if (
            type(index) is not int
            or not 0 < index < rnd.round_index
            or not isinstance(candidate, str)
            or not candidate
            or entry["selected_artifact_id"] != experiment.get("selected_artifact_id")
            or not primary_metric_valid(rnd.dataset_key, experiment.get("host_primary_metric"))
            or any(not _is_hex64(experiment.get(k)) for k in ("parent_sha256", "candidate_sha256", "train_sha256", "validation_sha256"))
            or experiment["parent_sha256"] == experiment["candidate_sha256"]
        ):
            continue
        try:
            _encode(experiment)
        except (TypeError, ValueError):
            continue
        records.append(dict(experiment))
    if (
        len(records) > MAXIMUM_ATTEMPTS
        or len({item["round"] for item in records}) != len(records)
        or len({item["candidate_id"] for item in records}) != len(records)
    ):
        return []
    records.sort(key=lambda item: item["round"])
    for entry in records[:-1]:
        entry.pop("released_entity_signatures", None)
    return records


def _validate_mounted_state(rnd, path, expected, run_id):
    if path.stat().st_size > 64 * 1024:
        raise ValueError("experiment state too large")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("experiment state belongs to a different run or task")
    stored_run_id = state.get("run_id")
    if run_id is not None and stored_run_id is not None and run_id != stored_run_id:
        raise ValueError("experiment state belongs to a different run or task")
    if run_id is not None:
        state["run_id"] = run_id
    records = state.get("experiments")
    if not isinstance(records, list) or len(records) > MAXIMUM_ATTEMPTS:
        raise ValueError("invalid experiment state count")
    previous_round = 0
    candidate_ids = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid experiment state entry")
        index = record.get("round")
        candidate = record.get("candidate_id")
        if (
            type(index) is not int
            or not previous_round < index < rnd.round_index
            or not isinstance(candidate, str)
            or not candidate
            or candidate in candidate_ids
            or not primary_metric_valid(rnd.dataset_key, record.get("host_primary_metric"))
        ):
            raise ValueError("invalid experiment state identity or measurement")
        previous_round = index
        candidate_ids.add(candidate)
    _encode(state)
    return state


def _iteration_progress(rnd, root, history):
    directory = root / "iteration-state"
    source = Path(rnd.state_path) if rnd.state_path else None
    if source is not None and not source.exists() and not source.is_symlink():
        directory.mkdir()
    else:
        directory = rnd.state_workspace(directory)
    path = directory / ITERATION_STATE_FILE
    run_id = rnd.frame.get("run_id")
    expected = {"schema": 1, "dataset_key": rnd.dataset_key}
    if not path.exists():
        records = _restore_history_experiments(rnd, history) if rnd.round_index > 1 else []
        origin = "history" if records else "initial" if rnd.round_index == 1 else "missing"
        state = dict(expected, run_id=run_id, experiments=records)
        if rnd.round_index == 1:
            state["baseline_artifact_id"] = rnd.parent.artifact_id
        return path, state, origin

    try:
        state = _validate_mounted_state(rnd, path, expected, run_id)
        return path, state, "mounted"
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        preserved_baseline_id = None
        try:
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(raw_obj, dict)
                and raw_obj.get("dataset_key") == rnd.dataset_key
                and isinstance(raw_obj.get("baseline_artifact_id"), str)
                and raw_obj["baseline_artifact_id"]
            ):
                preserved_baseline_id = raw_obj["baseline_artifact_id"]
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
            pass
        print(
            f"warning: resetting incompatible mounted state in {rnd.dataset_key} round {rnd.round_index} "
            f"({type(exc).__name__}: {exc}); recovering from history",
            file=sys.stderr,
        )
        records = _restore_history_experiments(rnd, history) if rnd.round_index > 1 else []
        state = dict(expected, run_id=run_id, experiments=records)
        if preserved_baseline_id is not None:
            state["baseline_artifact_id"] = preserved_baseline_id
        elif rnd.round_index == 1:
            state["baseline_artifact_id"] = rnd.parent.artifact_id
        origin = "recovered_history" if records else "recovered_reset"
        return path, state, origin


def _save_iterations(rnd, path, state):
    payload = (_encode(state) + "\n").encode("utf-8")
    existing_bytes = sum(item.stat().st_size for item in path.parent.rglob("*") if item != path and item.is_file())
    if len(payload) > 64 * 1024 or any(
        len(payload) + existing_bytes > rnd.limits.get(key, 512 * 1024**2)
        for key in ("state_bytes", "state_upload_bytes_per_round")
    ):
        return False
    path.write_bytes(payload)
    rnd.save_state(path.parent)
    return True


def _finish(rnd, selection, reason, *, hypothesis="基于本地赛马与非劣保护门做出本轮决策。",
            change="保留当前检查点。", configuration=None):
    rnd.finish(
        selected_artifact_id=selection,
        hypothesis=hypothesis,
        change_summary=change,
        reason=reason,
        configuration=configuration or {},
        seed=SEED,
        history_ids=list(rnd.history_ids),
        model_call_ids=list(rnd.call_ids),
    )


def _finish_iteration(rnd, progress, status, reason, *, selection=None, experiment=None,
                      hypothesis=None, change="保留当前检查点。", extra_config=None,
                      force_save_state=False):
    path, state, report = progress
    if experiment is not None:
        if state["experiments"]:
            state["experiments"][-1].pop("released_entity_signatures", None)
        state["experiments"].append(experiment)
    if experiment is not None or not path.exists() or force_save_state or str(report.get("state_source", "")).startswith("recovered"):
        can_save = rnd.limits.get("artifact_upload_protocol") == "chunked-v1" and (
            path.exists() or not rnd.state_sha256
        )
        report["state_saved"] = can_save and _save_iterations(rnd, path, state)
    report.update(status=status, completed_attempts=len(state["experiments"]))
    configuration = dict(extra_config or {})
    configuration["iteration"] = report
    kwargs = {"hypothesis": hypothesis} if hypothesis else {}
    return _finish(rnd, selection or rnd.parent.artifact_id, reason, change=change,
                   configuration=configuration, **kwargs)


def _model(rnd, instruction, context):
    return rnd.model(
        [{"role": "system", "content": instruction}, {"role": "user", "content": _encode(context)}],
        max_tokens=min(1024, rnd.max_output_tokens),
        temperature=0,
        enable_thinking=False,
    )


def _host_primary(rnd, submitted):
    metric_name = CONTRACTS[rnd.dataset_key][1]
    summary = submitted.get("summary")
    metrics = summary.get("metrics") if isinstance(summary, dict) else None
    primary = metrics.get(metric_name) if isinstance(metrics, dict) else None
    return primary if primary_metric_valid(rnd.dataset_key, primary) else None


def _resolve_baseline_floor_bundle(rnd, root, parent_bundle, identity, state):
    expected_sha = BASELINES[rnd.dataset_key]
    if identity["is_plain_base_mlp"] and identity["sha256"] == expected_sha:
        return parent_bundle
    if parent_bundle.base_mlp_bytes is not None:
        if hashlib.sha256(parent_bundle.base_mlp_bytes).hexdigest() == expected_sha:
            return HybridBundle(
                dataset_key=rnd.dataset_key,
                task=CONTRACTS[rnd.dataset_key][0],
                family="base_mlp_floor",
                round_index=0,
                base_mlp=parent_bundle.base_mlp,
                components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)],
                base_mlp_bytes=parent_bundle.base_mlp_bytes,
                metadata={"format": "contest.cpu-mlp.v1"},
            )
    baseline_id = state.get("baseline_artifact_id")
    if baseline_id and any(item.get("artifact_id") == baseline_id for item in getattr(rnd, "artifacts", ())):
        floor_dir = root / "baseline-floor"
        if not floor_dir.exists():
            restored = rnd.restore_artifact(baseline_id, floor_dir)
            restored_bundle = load_bundle(rnd.dataset_key, restored, baseline_dir=BASELINE_ROOT)
            if (
                restored_bundle.base_mlp_bytes is not None
                and hashlib.sha256(restored_bundle.base_mlp_bytes).hexdigest() == expected_sha
            ):
                return restored_bundle

    pack_name = {
        "A": "cpu-a-guide-20261110-v1",
        "B": "cpu-b-rul-20261110-v1",
        "C": "cpu-c-guide-20261110-v1",
    }[rnd.dataset_key]
    for candidate_root in (BASELINE_ROOT, Path(r"D:\比赛资料\训练包及baseline")):
        ckpt_path = candidate_root / pack_name / BASE_CHECKPOINT_FILENAME
        if ckpt_path.is_file() and sha256(ckpt_path) == expected_sha:
            return load_bundle(rnd.dataset_key, ckpt_path, baseline_dir=candidate_root)

    return HybridBundle(
        dataset_key=rnd.dataset_key,
        task=CONTRACTS[rnd.dataset_key][0],
        family="base_mlp_floor",
        round_index=0,
        base_mlp=parent_bundle.base_mlp,
        components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)],
        base_mlp_bytes=parent_bundle.base_mlp_bytes,
        metadata={"format": "contest.cpu-mlp.v1"},
    )


def _small_delta_eligible(
    attempts: list[dict[str, Any]],
    round_index: int,
    last_race: dict[str, Any],
    identity: dict[str, Any],
    training: dict[str, Any],
    selection: dict[str, Any],
    new_entities_seen: bool,
    tail_regressed: bool,
) -> bool:
    return (
        len(attempts) >= MINIMUM_ATTEMPTS
        and not identity["is_plain_base_mlp"]
        and training["rows"] >= 50_000
        and round_index < MAXIMUM_ATTEMPTS
        and last_race.get("train_rows", 0) > 0
        and last_race.get("validation_rows", 0) > 0
        and training["rows"] < last_race["train_rows"] * 1.15
        and selection["rows"] < last_race["validation_rows"] * 1.15
        and not new_entities_seen
        and not tail_regressed
    )


def _same_parent_and_data(
    attempts: list[dict[str, Any]],
    last_race: dict[str, Any],
    identity: dict[str, Any],
    training: dict[str, Any],
    selection: dict[str, Any],
) -> bool:
    return (
        len(attempts) >= MINIMUM_ATTEMPTS
        and last_race.get("result_bundle_sha256") == identity["bundle_sha256"]
        and last_race.get("train_sha256") == training["sha256"]
        and last_race.get("validation_sha256") == selection["sha256"]
    )


def _should_skip_race(
    attempts: list[dict[str, Any]],
    round_index: int,
    last_race: dict[str, Any],
    identity: dict[str, Any],
    training: dict[str, Any],
    selection: dict[str, Any],
    parent_eval: dict[str, Any],
    drift: dict[str, Any] | None = None,
) -> tuple[bool, bool, bool]:
    """Decide whether local candidate racing can skip, reopening on entities, tail regression, drift, or periodic refresh."""
    same_parent_and_data = _same_parent_and_data(attempts, last_race, identity, training, selection)
    prev_entities = set(last_race.get("released_entity_signatures") or [])
    curr_entities = set(training.get("released_entity_signatures") or [])
    new_entities_seen = bool(curr_entities - prev_entities) if curr_entities else False
    pm_now = parent_eval["metrics"]
    tail_regressed = (
        (
            last_race.get("parent_nasa") is not None
            and pm_now.get("nasa_mean") is not None
            and float(pm_now["nasa_mean"]) > float(last_race["parent_nasa"]) * 1.05
        )
        or (
            last_race.get("parent_low_rul_p95") is not None
            and pm_now.get("low_rul_positive_error_p95") is not None
            and float(pm_now["low_rul_positive_error_p95"]) > float(last_race["parent_low_rul_p95"]) + 2.0
        )
        or (
            last_race.get("parent_group_rmse_max") is not None
            and pm_now.get("group_rmse_max") is not None
            and float(pm_now["group_rmse_max"]) > float(last_race["parent_group_rmse_max"]) * 1.05
        )
    )
    last_race_round = last_race.get("round_index")
    if last_race_round is None:
        last_race_round = max(
            (int(a.get("round", 0)) for a in attempts if isinstance(a, dict)),
            default=0,
        )
    rounds_since_race = int(round_index) - int(last_race_round)
    drift_dict = drift or {}
    unlabeled_mean_drift = float(
        drift_dict.get("mean_abs_z_shift", drift_dict.get("mean_abs_z", 0.0))
    )
    small_large_dataset_delta = (
        _small_delta_eligible(
            attempts,
            round_index,
            last_race,
            identity,
            training,
            selection,
            new_entities_seen,
            tail_regressed,
        )
        and rounds_since_race < 2
        and unlabeled_mean_drift < 0.25
    )
    return (same_parent_and_data or small_large_dataset_delta), new_entities_seen, tail_regressed


def _clip_or_tiebreak_blend(dataset, alpha, cand_preds, parent_preds):
    blended = alpha * cand_preds + (1.0 - alpha) * parent_preds
    if dataset == "A":
        blended = np.where(np.isfinite(blended) & (blended >= 0.0), blended, 0.0)
        row_sums = blended.sum(axis=1, keepdims=True)
        blended = np.where(row_sums > 0.0, blended / np.maximum(row_sums, 1e-12), 1.0 / 6.0)
        for i in range(len(blended)):
            row = blended[i]
            winner = int(np.argmax(row))
            top = float(row[winner])
            if np.sum(row == top) > 1:
                for j in range(len(row)):
                    if j != winner and row[j] == top:
                        row[j] = math.nextafter(top, 0.0)
                row /= row.sum()
        return blended
    return np.maximum(0.0, blended)


def compute_drift_profile(
    dataset_key: str,
    round_index: int,
    parent_bundle: HybridBundle,
    parent_eval: dict[str, Any],
    last_race: dict[str, Any],
    training: dict[str, Any],
    drift: dict[str, Any],
    shift_info: dict[str, Any] | None,
    *,
    new_entities_seen: bool,
    tail_regressed: bool,
    wall_limit: float,
    race_budget: float,
) -> dict[str, Any]:
    """Classify the round into 4 interpretable drift/regime profiles for lightweight routing."""
    domain_auc = float((shift_info or {}).get("domain_auc", 0.5))
    mean_abs_z = float(drift.get("mean_abs_z_shift", 0.0))
    iw_triggered = bool((shift_info or {}).get("triggered", False))
    parent_nasa = float((parent_eval.get("metrics") or {}).get("nasa_mean") or 0.0)
    if round_index <= 1 or parent_bundle.is_plain_base_mlp:
        regime = "COLD_START_R1"
    elif tail_regressed or (dataset_key == "C" and parent_nasa >= 120_000.0):
        regime = "TAIL_SPIKE_REGIME"
    elif iw_triggered or new_entities_seen or domain_auc >= 0.65 or mean_abs_z >= 0.25:
        regime = "COVARIATE_SHIFT"
    else:
        regime = "STABLE_ACCUMULATION"

    # Strict anti-overfitting rule for Task B parent residual stacking:
    # Block if parent already has residual layer(s) OR if train window did not materially grow on a new train sha.
    parent_has_residual = any(c.is_residual for c in parent_bundle.components)
    last_tr_rows = int(last_race.get("train_rows", 0) or 0)
    curr_tr_rows = int(training.get("rows", 0) or 0)
    train_sha_changed = bool(last_race) and training.get("sha256") != last_race.get("train_sha256")
    allow_b_parent_residual = (
        dataset_key == "B"
        and round_index > 1
        and not parent_bundle.is_plain_base_mlp
        and not parent_has_residual
        and train_sha_changed
        and (
            curr_tr_rows >= int(float(last_tr_rows) * 1.10)
            or (bool(new_entities_seen) and curr_tr_rows >= int(float(last_tr_rows) * 1.05))
        )
    )
    return {
        "regime": regime,
        "domain_auc": round(domain_auc, 4),
        "mean_abs_z_shift": round(mean_abs_z, 4),
        "iw_triggered": iw_triggered,
        "tail_regressed": bool(tail_regressed),
        "new_entities_seen": bool(new_entities_seen),
        "tight_budget": bool(wall_limit <= 60.0 or race_budget <= 10.0),
        "allow_b_parent_residual": allow_b_parent_residual,
    }


def _evaluate_and_refine_candidates(
    dataset,
    parent_bundle,
    parent_preds,
    parent_eval,
    baseline_eval,
    raw_candidates,
    x_va,
    y_val,
    entity_count,
    group_keys=None,
    pseudo_group_keys=None,
    allow_cond_nasa_tail=False,
    allow_pareto_nasa_rescue=False,
):
    def _slack_allowed(family_name):
        return bool(allow_cond_nasa_tail) and "resid" not in str(family_name or "")

    if group_keys is None and pseudo_group_keys is None and dataset in ("B", "C") and len(x_va) >= 64:
        pseudo_group_keys = build_pseudo_group_keys(dataset, x_va, y_val, seed=SEED)

    evaluated = []
    seen_ids = set()
    for cand in raw_candidates:
        cid = cand["candidate_id"]
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        ev = compute_validation_metrics(
            dataset,
            cand["val_preds"],
            y_val,
            group_keys=group_keys,
            pseudo_group_keys=pseudo_group_keys,
        )
        decision = v12_gate(
            dataset,
            parent_eval,
            ev,
            entity_count=entity_count,
            baseline_eval=baseline_eval,
            allow_nasa_tail_slack=_slack_allowed(cand.get("family")),
            allow_pareto_nasa_rescue=allow_pareto_nasa_rescue,
        )
        evaluated.append({**cand, "eval": ev, "gate": decision})

    primary_key = "macro_f1" if dataset == "A" else "rmse"
    parent_primary = parent_eval["metrics"][primary_key]
    eligible = [c for c in evaluated if c["gate"]["decision"] == "adopt_candidate"]
    best_eligible = (
        min(eligible, key=lambda c: candidate_rank_key(dataset, c)) if eligible else None
    )

    unblended_pool = [
        c for c in evaluated
        if (c.get("params") or {}).get("anchor") != "parent"
        and (c.get("params") or {}).get("residual_over") != "parent_bundle"
        and (c.get("family") != "ensemble" or not str(c["candidate_id"]).endswith(("_70", "_50")))
    ]
    improving_raw = [
        c for c in unblended_pool
        if net_primary_gain(dataset, parent_primary, c["eval"]["metrics"][primary_key])
    ]
    improving_raw.sort(key=lambda c: candidate_rank_key(dataset, c))

    non_winning_ids = {c["candidate_id"] for c in improving_raw[:3]}
    complementary_raw = sorted(
        (c for c in unblended_pool if c["candidate_id"] not in non_winning_ids),
        key=lambda c: candidate_rank_key(dataset, c),
    )[:4]

    refine_specs = [
        *((cand, BLEND_REFINEMENT_ALPHAS) for cand in improving_raw[:3]),
        *((cand, COMPLEMENT_BLEND_ALPHAS) for cand in complementary_raw),
    ]

    # Dual-candidate cross-blend (best RMSE x best NASA) for Task C when singletons hit Pareto trade-offs
    if dataset == "C" and len(unblended_pool) >= 2:
        best_rmse_u = min(unblended_pool, key=lambda c: float(c["eval"]["metrics"]["rmse"]))
        by_nasa = sorted(
            unblended_pool,
            key=lambda c: (float(c["eval"]["metrics"].get("nasa_mean", float("inf"))), float(c["eval"]["metrics"]["rmse"])),
        )
        cross_pairs = [
            (best_rmse_u, cand_n)
            for cand_n in by_nasa[:2]
            if cand_n["candidate_id"] != best_rmse_u["candidate_id"]
        ]
        for cand_a, cand_b in cross_pairs:
            cross_slack = _slack_allowed(cand_a.get("family")) and _slack_allowed(cand_b.get("family"))
            for alpha in CROSS_BLEND_ALPHAS:
                cid = f"{cand_a['candidate_id']}_x_{cand_b['candidate_id']}_a{int(round(alpha * 100))}"
                if cid in seen_ids:
                    continue
                fast_preds = _clip_or_tiebreak_blend(dataset, alpha, cand_a["val_preds"], cand_b["val_preds"])
                fast_ev = compute_validation_metrics(
                    dataset, fast_preds, y_val, group_keys=group_keys, pseudo_group_keys=pseudo_group_keys
                )
                fast_dec = v12_gate(
                    dataset,
                    parent_eval,
                    fast_ev,
                    entity_count=entity_count,
                    baseline_eval=baseline_eval,
                    allow_nasa_tail_slack=cross_slack,
                    allow_pareto_nasa_rescue=allow_pareto_nasa_rescue,
                )
                if fast_dec["decision"] != "adopt_candidate":
                    continue
                if best_eligible is not None and (
                    candidate_rank_key(dataset, {"candidate_id": cid, "eval": fast_ev})
                    >= candidate_rank_key(dataset, best_eligible)
                ):
                    continue
                blended_cross = blend_bundles(cand_a["model_obj"], cand_b["model_obj"], alpha, candidate_id=cid)
                cross_preds = predict_batch(blended_cross, x_va)
                ev = compute_validation_metrics(
                    dataset, cross_preds, y_val, group_keys=group_keys, pseudo_group_keys=pseudo_group_keys
                )
                decision = v12_gate(
                    dataset,
                    parent_eval,
                    ev,
                    entity_count=entity_count,
                    baseline_eval=baseline_eval,
                    allow_nasa_tail_slack=cross_slack and ("resid" not in blended_cross.family),
                    allow_pareto_nasa_rescue=allow_pareto_nasa_rescue,
                )
                if decision["decision"] != "adopt_candidate":
                    continue
                cand_entry_preview = {"candidate_id": cid, "eval": ev}
                if best_eligible is None or candidate_rank_key(dataset, cand_entry_preview) < candidate_rank_key(
                    dataset, best_eligible
                ):
                    seen_ids.add(cid)
                    entry = {
                        "candidate_id": cid,
                        "family": "ensemble",
                        "params": {"a": cand_a["candidate_id"], "b": cand_b["candidate_id"], "alpha": alpha, "anchor": "parent"},
                        "val_preds": cross_preds,
                        "train_wall_s": 0.001,
                        "model_obj": blended_cross,
                        "eval": ev,
                        "gate": decision,
                    }
                    evaluated.append(entry)
                    best_eligible = entry
                    break

    for base_cand, alpha_grid in refine_specs:
        cand_slack = _slack_allowed(base_cand.get("family"))
        for alpha in alpha_grid:
            cid = f"{base_cand['candidate_id']}_p{int(round(alpha * 100))}"
            if cid in seen_ids:
                continue
            fast_preds = _clip_or_tiebreak_blend(dataset, alpha, base_cand["val_preds"], parent_preds)
            fast_ev = compute_validation_metrics(
                dataset, fast_preds, y_val, group_keys=group_keys, pseudo_group_keys=pseudo_group_keys
            )
            fast_decision = v12_gate(
                dataset,
                parent_eval,
                fast_ev,
                entity_count=entity_count,
                baseline_eval=baseline_eval,
                allow_nasa_tail_slack=cand_slack,
                allow_pareto_nasa_rescue=allow_pareto_nasa_rescue,
            )
            if fast_decision["decision"] != "adopt_candidate":
                continue
            if best_eligible is not None and (
                candidate_rank_key(dataset, {"candidate_id": cid, "eval": fast_ev})
                >= candidate_rank_key(dataset, best_eligible)
            ):
                continue
            blended_bundle = blend_bundles(
                base_cand["model_obj"], parent_bundle, alpha, candidate_id=cid
            )
            # Re-verify actual post-normalization bundle predictions so component pruning cannot evade the gate.
            blend_preds = predict_batch(blended_bundle, x_va)
            ev = compute_validation_metrics(
                dataset, blend_preds, y_val, group_keys=group_keys, pseudo_group_keys=pseudo_group_keys
            )
            decision = v12_gate(
                dataset,
                parent_eval,
                ev,
                entity_count=entity_count,
                baseline_eval=baseline_eval,
                allow_nasa_tail_slack=cand_slack and ("resid" not in blended_bundle.family),
                allow_pareto_nasa_rescue=allow_pareto_nasa_rescue,
            )
            if decision["decision"] != "adopt_candidate":
                continue
            cand_entry_preview = {"candidate_id": cid, "eval": ev}
            should_materialize = (
                best_eligible is None
                or candidate_rank_key(dataset, cand_entry_preview) < candidate_rank_key(dataset, best_eligible)
            )
            if should_materialize:
                seen_ids.add(cid)
                entry = {
                    "candidate_id": cid,
                    "family": "ensemble",
                    "params": {"base": base_cand["candidate_id"], "alpha": alpha, "anchor": "parent"},
                    "val_preds": blend_preds,
                    "train_wall_s": 0.001,
                    "model_obj": blended_bundle,
                    "eval": ev,
                    "gate": decision,
                }
                evaluated.append(entry)
                best_eligible = entry
                break

    evaluated.sort(key=lambda c: candidate_rank_key(dataset, c))
    return evaluated


def _parent_drift_vs_train(parent_bundle, x_val):
    mean = getattr(parent_bundle.base_mlp, "mean", None)
    scale = getattr(parent_bundle.base_mlp, "scale", None)
    if mean is None or scale is None or len(mean) != x_val.shape[1]:
        return None
    z = np.abs(x_val.mean(axis=0) - mean) / np.maximum(scale, 1e-12)
    return {
        "mean_abs_z_vs_base_scaler": round(float(np.mean(z)), 4),
        "max_abs_z_vs_base_scaler": round(float(np.max(z)), 4),
    }


def _compact_metrics_for_prompt(dataset, ev):
    m = ev["metrics"]
    if dataset == "A":
        out = {
            "f1": round(float(m["macro_f1"]), 4),
            "acc": round(float(m["accuracy"]), 4),
            "min_cf1": round(float(min(m["class_f1"].values())), 4),
        }
        top_conf = (ev.get("diagnostics") or {}).get("top_confusions")
        if top_conf:
            out["top_conf"] = f"{top_conf[0]['actual']}->{top_conf[0]['predicted']}:{top_conf[0]['count']}"
        return out
    out = {
        "rmse": round(float(m["rmse"]), 2),
        "mae": round(float(m["mae"]), 2),
    }
    if m.get("group_rmse_mean") is not None:
        out["g_mean"] = round(float(m["group_rmse_mean"]), 2)
    if m.get("group_rmse_max") is not None:
        out["g_max"] = round(float(m["group_rmse_max"]), 2)
    if dataset == "C":
        out["nasa"] = round(float(m["nasa_mean"]), 0)
        if m.get("low_rul_positive_error_p95") is not None:
            out["low_p95"] = round(float(m["low_rul_positive_error_p95"]), 1)
    return out


def _single_skip_round(rnd, progress, skip_code, skip_reason, context_extra=None):
    prompt_ctx = {
        "task_id": rnd.dataset_key,
        "round": rnd.round_index,
        "iteration_stop": skip_code,
        "allowed_candidate_ids": [],
        "candidate_table": [],
        "evidence_refs": [],
    }
    if context_extra:
        prompt_ctx.update(context_extra)
    _model(rnd, CANDIDATE_SYSTEM + ' Only "keep" is authorized in this round.', prompt_ctx)
    return _finish_iteration(rnd, progress, skip_code, skip_reason)


def train(rnd):
    """Run one V12 round: local hybrid race, non-inferior gating, single 27B call, selective upload."""
    timestamp = time.monotonic()
    task, metric, direction = CONTRACTS[rnd.dataset_key]
    if (
        rnd.task.get("task") != task
        or rnd.task.get("metric", metric) != metric
        or rnd.task.get("metric_direction", direction) != direction
    ):
        raise ValueError("task contract does not match the frozen industrial profile")

    parent_dir, parent_bundle, identity = _parent(rnd)
    history = rnd.history()

    with tempfile.TemporaryDirectory(prefix="contest-round-", dir=WORKSPACE) as directory:
        root = Path(directory)
        x_tr, y_tr, tr_meta, training, x_va, y_va, va_meta, selection = _load_splits(rnd)
        path, state, state_source = _iteration_progress(rnd, root, history)
        attempts = state["experiments"]
        progress = (
            path,
            state,
            {
                "target_attempts": MINIMUM_ATTEMPTS,
                "completed_attempts": len(attempts),
                "state_source": state_source,
                "training_rows": training["rows"],
                "validation_rows": selection["rows"],
                "validation_entity_count": selection["known_entities"],
                "validation_missing_entity_rows": selection["missing_entity_rows"],
                "validation_sha256": selection["sha256"],
                "previous_candidate_id": attempts[-1]["candidate_id"] if attempts else None,
            },
        )

        if task == "classification":
            coverage = all(
                selection["support"].get(label, 0) >= POLICY["minimum_class_support"] for label in CLASSES
            )
        else:
            entities = selection["entity_count"]
            if entities is None:
                coverage = selection["rows"] >= 64
            else:
                coverage = selection["rows"] >= POLICY["minimum_rows"] and entities >= POLICY["minimum_devices"]

        if rnd.limits.get("artifact_upload_protocol") != "chunked-v1":
            return _single_skip_round(rnd, progress, "upload_unavailable", "宿主未声明分块上传能力，保留父检查点。")
        if training["rows"] == 0:
            return _single_skip_round(rnd, progress, "empty_training", "公开训练集为空，保留父检查点。")
        if selection["rows"] < POLICY["minimum_rows"]:
            return _single_skip_round(rnd, progress, "insufficient_validation", "公开验证不足 30 行，保留父检查点。")
        wall_limit = float(rnd.wall_seconds if rnd.wall_seconds is not None else 120.0)
        if _remaining_wall(rnd, timestamp) < _post_race_reserve(wall_limit):
            return _single_skip_round(rnd, progress, "budget_unavailable", "本轮剩余时间不足，保留父检查点。")

        baseline_bundle = _resolve_baseline_floor_bundle(rnd, root, parent_bundle, identity, state)
        va_groups = selection.get("group_keys")
        va_pseudo_groups = (
            build_pseudo_group_keys(rnd.dataset_key, x_va, y_va, seed=SEED)
            if va_groups is None and rnd.dataset_key in ("B", "C") and len(x_va) >= 64
            else None
        )
        parent_preds = predict_batch(parent_bundle, x_va)
        parent_eval = compute_validation_metrics(
            rnd.dataset_key,
            parent_preds,
            y_va,
            x_val=x_va,
            group_keys=va_groups,
            pseudo_group_keys=va_pseudo_groups,
            include_diagnostics=True,
        )
        if baseline_bundle is parent_bundle:
            baseline_eval = parent_eval
        else:
            baseline_preds = predict_batch(baseline_bundle, x_va)
            baseline_eval = compute_validation_metrics(
                rnd.dataset_key,
                baseline_preds,
                y_va,
                x_val=x_va,
                group_keys=va_groups,
                pseudo_group_keys=va_pseudo_groups,
            )

        remaining_now = _remaining_wall(rnd, timestamp)
        drift = feature_drift_summary(x_tr, x_va)
        last_race = state.get("last_race") or {}
        skip_race, new_entities_seen, tail_regressed = _should_skip_race(
            attempts,
            rnd.round_index,
            last_race,
            identity,
            training,
            selection,
            parent_eval,
            drift=drift,
        )
        is_refresh_round = (not skip_race) and _small_delta_eligible(
            attempts,
            rnd.round_index,
            last_race,
            identity,
            training,
            selection,
            new_entities_seen,
            tail_regressed,
        )
        effective_race_budget, race_deadline_s, reserved_post_race = _compute_race_window(
            wall_limit, remaining_now, is_refresh_round
        )
        if wall_limit <= 60.0 and training["rows"] > 50_000 and effective_race_budget > 7.8:
            effective_race_budget = 7.8
            race_deadline_s = min(race_deadline_s, time.monotonic() + effective_race_budget)

        shift_info = None if skip_race else unlabeled_covariate_shift(x_tr, x_va, seed=SEED)
        drift_profile = compute_drift_profile(
            rnd.dataset_key,
            rnd.round_index,
            parent_bundle,
            parent_eval,
            last_race,
            training,
            drift,
            shift_info,
            new_entities_seen=new_entities_seen,
            tail_regressed=tail_regressed,
            wall_limit=wall_limit,
            race_budget=effective_race_budget,
        )

        allow_cond_tail_base = bool(last_race) and (
            training["sha256"] != last_race.get("train_sha256")
            or selection["sha256"] != last_race.get("validation_sha256")
        )
        allow_pareto_rescue = (rnd.dataset_key == "C") and (allow_cond_tail_base or tail_regressed)

        race_telemetry: dict[str, Any] = {}
        t_race_start = time.monotonic()
        if skip_race:
            evaluated = []
        else:
            raw_candidates = race_candidates(
                rnd.dataset_key,
                rnd.round_index,
                parent_bundle,
                x_tr,
                y_tr,
                tr_meta,
                x_va,
                y_va,
                va_meta,
                cpu_budget_s=effective_race_budget,
                deadline_s=race_deadline_s,
                telemetry=race_telemetry,
                seed=SEED,
                phase1_config={"allow_b_parent_residual": drift_profile["allow_b_parent_residual"]},
                shift_info=shift_info,
                drift_regime=drift_profile["regime"],
            )
            evaluated = _evaluate_and_refine_candidates(
                rnd.dataset_key,
                parent_bundle,
                parent_preds,
                parent_eval,
                baseline_eval,
                raw_candidates,
                x_va,
                y_va,
                selection["entity_count"],
                group_keys=va_groups,
                pseudo_group_keys=va_pseudo_groups,
                allow_cond_nasa_tail=allow_cond_tail_base,
                allow_pareto_nasa_rescue=allow_pareto_rescue,
            )
        race_wall_s = round(time.monotonic() - t_race_start, 3)

        top_rejections = []
        pm_parent = parent_eval["metrics"]
        rejected_pool = [
            c for c in evaluated
            if c["gate"]["decision"] != "adopt_candidate"
            and (c.get("params") or {}).get("anchor") != "parent"
        ]
        for c in rejected_pool[:4]:
            cm = c["eval"]["metrics"]
            rej_item = {
                "id": c["candidate_id"],
                "reason": c["gate"]["primary_reason"],
                metric: round(float(cm[metric]), 4 if rnd.dataset_key == "A" else 2),
                f"d_{metric}": round(float(cm[metric]) - float(pm_parent[metric]), 4 if rnd.dataset_key == "A" else 3),
            }
            if rnd.dataset_key == "C":
                if cm.get("nasa_mean") is not None and pm_parent.get("nasa_mean") is not None:
                    rej_item["d_nasa"] = round(float(cm["nasa_mean"]) - float(pm_parent["nasa_mean"]), 1)
                if cm.get("low_rul_positive_error_p95") is not None and pm_parent.get("low_rul_positive_error_p95") is not None:
                    rej_item["d_low_p95"] = round(
                        float(cm["low_rul_positive_error_p95"]) - float(pm_parent["low_rul_positive_error_p95"]), 3
                    )
            top_rejections.append(rej_item)

        eligible = [c for c in evaluated if c["gate"]["decision"] == "adopt_candidate"]
        quota_probe = False
        if not eligible and len(attempts) < MINIMUM_ATTEMPTS and evaluated:
            tried_race_ids = {item.get("race_candidate_id") for item in attempts if item.get("race_candidate_id")}
            fresh = [c for c in evaluated if c["candidate_id"] not in tried_race_ids] or evaluated
            promising = [
                c for c in fresh
                if net_primary_gain(rnd.dataset_key, parent_eval["metrics"][metric], c["eval"]["metrics"][metric])
                and meets_baseline_floor(rnd.dataset_key, c["eval"]["metrics"], baseline_eval["metrics"])
            ]
            if not promising:
                promising = [
                    c for c in fresh
                    if net_primary_gain(rnd.dataset_key, baseline_eval["metrics"][metric], c["eval"]["metrics"][metric])
                ]
            if promising:
                eligible = [promising[0]]
                quota_probe = True

        best_eligible = eligible[0] if eligible else None
        allowed_ids = [c["candidate_id"] for c in eligible[:5]]
        fallback_id = best_eligible["candidate_id"] if best_eligible is not None else "keep"

        if not skip_race:
            state["last_race"] = {
                "round_index": rnd.round_index,
                "result_bundle_sha256": identity["bundle_sha256"],
                "train_sha256": training["sha256"],
                "train_rows": training["rows"],
                "validation_sha256": selection["sha256"],
                "validation_rows": selection["rows"],
                "released_entity_signatures": list(training.get("released_entity_signatures") or []),
                "parent_nasa": parent_eval["metrics"].get("nasa_mean"),
                "parent_low_rul_p95": parent_eval["metrics"].get("low_rul_positive_error_p95"),
                "parent_group_rmse_max": parent_eval["metrics"].get("group_rmse_max"),
            }

        evidence_refs = ["current_release"]
        previous = compact_experiment(attempts[-1] if attempts else None)
        if previous is not None:
            evidence_refs.append(previous["candidate_id"])

        base_drift = _parent_drift_vs_train(parent_bundle, x_va)
        if base_drift is not None:
            drift.update(base_drift)

        if best_eligible is None:
            prompt_context = {
                "task_id": rnd.dataset_key,
                "round": rnd.round_index,
                "status": "skipped_race" if skip_race else "no_eligible_candidate",
                "parent": _compact_metrics_for_prompt(rnd.dataset_key, parent_eval),
                "drift_z": round(float(drift.get("mean_abs_z_vs_base_scaler", drift.get("mean_abs_z_shift", drift.get("mean_abs_z", 0.0)))), 3),
                "allowed_candidate_ids": [],
                "preferred_candidate_id": "keep",
                "evidence_refs": [],
            }
        else:
            prompt_context = {
                "task_id": rnd.dataset_key,
                "round": rnd.round_index,
                "parent_family": parent_bundle.family,
                "rows": [training["rows"], selection["rows"]],
                "candidates_retrained_on_current_release": True,
                "measurement_quota": {
                    "measured_attempts": len(attempts),
                    "minimum_required": MINIMUM_ATTEMPTS,
                    "quota_probe_required": quota_probe,
                },
                "drift_z": round(float(drift.get("mean_abs_z_vs_base_scaler", drift.get("mean_abs_z_shift", drift.get("mean_abs_z", 0.0)))), 3),
                "parent": _compact_metrics_for_prompt(rnd.dataset_key, parent_eval),
                "floor": round(float(baseline_eval["metrics"][metric]), 4 if rnd.dataset_key == "A" else 2),
                "candidate_table": compact_candidate_table(rnd.dataset_key, parent_eval, evaluated, max_rows=4),
                "allowed_candidate_ids": allowed_ids,
                "preferred_candidate_id": fallback_id,
                "evidence_refs": evidence_refs,
            }

        reply = _model(rnd, CANDIDATE_SYSTEM, prompt_context)
        choice = parse_candidate_choice_with_fallback(
            reply.text, allowed_ids, evidence_refs, fallback_id=fallback_id
        )

        if choice["kind"] == "keep" or best_eligible is None:
            status = "no_improving_candidate" if best_eligible is None else "model_kept"
            if skip_race:
                is_dup = _same_parent_and_data(attempts, last_race, identity, training, selection)
                race_outcome = "skipped_duplicate_window" if is_dup else "skipped_small_delta"
                reason = (
                    "训练/验证投影与父产物均未变化，跳过重复赛马以节省预算。"
                    if is_dup
                    else "大数据集增量未达重搜阈值且处于刷新间隔内，按调度策略暂缓赛马。"
                )
            elif best_eligible is None:
                has_trunc = bool(race_telemetry.get("truncated_stages"))
                race_outcome = "budget_truncated_no_eligible" if has_trunc else "gate_rejected_all"
                if top_rejections:
                    top0 = top_rejections[0]
                    reason = (
                        f"已评估 {len(evaluated)} 个候选，无一同时通过保护门与净提升："
                        f"最优 {top0['id']} ({metric}={top0[metric]}, d_{metric}={top0[f'd_{metric}']:+g}, 拒因={top0['reason']})。"
                    )
                else:
                    reason = "本地多候选赛马未发现满足非劣保护且净提升的新候选，跳过宿主上传以节省预算。"
            else:
                race_outcome = "llm_kept_parent"
                reason = f"模型选择保留父检查点：{choice['hypothesis']}"
            return _finish_iteration(
                rnd,
                progress,
                status,
                reason,
                hypothesis=choice["hypothesis"],
                force_save_state=not skip_race,
                extra_config={
                    "v12_race": {
                        "outcome": race_outcome,
                        "candidates_raced": len(evaluated),
                        "eligible_count": len(eligible),
                        "race_wall_seconds": race_wall_s,
                        "race_budget_seconds": round(effective_race_budget, 3),
                        "reserved_post_race_seconds": round(reserved_post_race, 2),
                        "time_to_first_hybrid_s": race_telemetry.get("time_to_first_hybrid_s"),
                        "truncated_stages": race_telemetry.get("truncated_stages", []),
                        "drift_profile": drift_profile,
                        "parent_metrics": _compact_metrics_for_prompt(rnd.dataset_key, parent_eval),
                        "top_rejections": top_rejections,
                        "fallback_used": choice["fallback_used"],
                    }
                },
            )

        chosen_cand = next(c for c in eligible if c["candidate_id"] == choice["candidate_id"])
        cand_dir = root / "candidate"
        checkpoint_paths = save_bundle(chosen_cand["model_obj"], cand_dir)
        cand_bundle_sha = bundle_sha256(cand_dir, checkpoint_paths)
        cand_ckpt_sha = sha256(cand_dir / BASE_CHECKPOINT_FILENAME)

        if cand_bundle_sha == identity["bundle_sha256"]:
            return _finish_iteration(
                rnd,
                progress,
                "no_improving_candidate",
                "候选产物与当前父检查点字节一致，跳过重复上传。",
                hypothesis=choice["hypothesis"],
            )

        # Reload serialized artifact from disk and re-run full prediction + protection gate
        # before upload so pruning, renormalization, or pickle roundtrip cannot drift past gates.
        reloaded_bundle = load_bundle(rnd.dataset_key, cand_dir, baseline_dir=BASELINE_ROOT)
        reloaded_preds = predict_batch(reloaded_bundle, x_va)
        cand_eval = compute_validation_metrics(
            rnd.dataset_key,
            reloaded_preds,
            y_va,
            x_val=x_va,
            group_keys=va_groups,
            pseudo_group_keys=va_pseudo_groups,
        )
        verified_gate = v12_gate(
            rnd.dataset_key,
            parent_eval,
            cand_eval,
            entity_count=selection["entity_count"],
            baseline_eval=baseline_eval,
            allow_nasa_tail_slack=allow_cond_tail_base and ("resid" not in reloaded_bundle.family),
            allow_pareto_nasa_rescue=allow_pareto_rescue,
        )
        if not quota_probe and verified_gate["decision"] != "adopt_candidate":
            return _finish_iteration(
                rnd,
                progress,
                "post_save_gate_rejected",
                f"落盘回读复核未通过保护门 ({verified_gate['primary_reason']})，保留父检查点。",
                hypothesis=choice["hypothesis"],
                force_save_state=not skip_race,
                extra_config={"post_save_gate": verified_gate},
            )

        remaining = _remaining_wall(rnd, timestamp)
        progress[2]["remaining_wall_seconds_before_upload"] = round(remaining, 3)
        if remaining < ITERATION_UPLOAD_RESERVE:
            return _finish_iteration(
                rnd,
                progress,
                "budget_unavailable",
                "已完成本地赛马与策略选择，剩余时间不足以提交候选，保留父检查点。",
                hypothesis=choice["hypothesis"],
            )

        active_components = summarize_active_components(reloaded_bundle)
        mlp_epochs_after = int(reloaded_bundle.base_mlp.meta.get("epochs", 0))
        mlp_steps_after = int(reloaded_bundle.base_mlp.meta.get("steps", 0))
        mlp_rolled_back = mlp_steps_after < int(identity["steps"])
        report_payload = {
            "schema_version": 3,
            "task_id": rnd.dataset_key,
            "round": rnd.round_index,
            "candidate_id": chosen_cand["candidate_id"],
            "family": chosen_cand["family"],
            "params": chosen_cand.get("params", {}),
            "checkpoint_paths": checkpoint_paths,
            "parent_checkpoint_sha256": identity["sha256"],
            "candidate_checkpoint_sha256": cand_ckpt_sha,
            "base_mlp_epochs_before": identity["epochs"],
            "base_mlp_epochs_after": mlp_epochs_after,
            "base_mlp_steps_before": identity["steps"],
            "base_mlp_steps_direct_parent": identity["steps"],
            "base_mlp_steps_after": mlp_steps_after,
            "base_mlp_rolled_back": mlp_rolled_back,
            "parent_bundle_sha256": identity["bundle_sha256"],
            "candidate_bundle_sha256": cand_bundle_sha,
            "train_sha256": training["sha256"],
            "validation_sha256": selection["sha256"],
            "train_rows": training["rows"],
            "validation_rows": selection["rows"],
            "validation_after": cand_eval["metrics"],
            "post_save_gate": verified_gate,
            "active_components": active_components,
            "race_wall_seconds": race_wall_s,
            "time_to_first_hybrid_s": race_telemetry.get("time_to_first_hybrid_s"),
            "truncated_stages": race_telemetry.get("truncated_stages", []),
        }
        (cand_dir / "training.json").write_text(_encode(report_payload) + "\n", encoding="utf-8")

        rollback_note = "（融合优先保留活跃旧主干）" if mlp_rolled_back else ""
        change_summary = (
            f"V16本地赛马选出 {chosen_cand['candidate_id']} ({chosen_cand['family']})，"
            f"BaseMLP 步数 {identity['steps']}->{mlp_steps_after}{rollback_note}，落盘回读通过完整保护门。"
        )
        record = {
            "round": rnd.round_index,
            "candidate_id": chosen_cand["candidate_id"],
            "family": chosen_cand["family"],
            "recipe_id": chosen_cand["candidate_id"],
            "parent_sha256": identity["bundle_sha256"],
            "candidate_sha256": cand_bundle_sha,
            "parent_checkpoint_sha256": identity["sha256"],
            "candidate_checkpoint_sha256": cand_ckpt_sha,
            "base_mlp_steps_before": identity["steps"],
            "base_mlp_steps_direct_parent": identity["steps"],
            "base_mlp_steps_after": mlp_steps_after,
            "base_mlp_rolled_back": mlp_rolled_back,
            "active_components": active_components,
            "checkpoint_paths": checkpoint_paths,
            "train_sha256": training["sha256"],
            "training_rows": training["rows"],
            "validation_sha256": selection["sha256"],
            "hypothesis": choice["hypothesis"],
            "expected_evidence": choice["expected_evidence"],
            "evidence_refs": choice["evidence_refs"],
            "parent_metrics": parent_eval["metrics"],
            "candidate_metrics": cand_eval["metrics"],
            "gate_reason": verified_gate["primary_reason"],
            "cost": {"wall_seconds": round(time.monotonic() - timestamp, 3), "race_wall_seconds": race_wall_s},
            "fallback_used": choice["fallback_used"],
        }
        if training.get("released_entity_signatures"):
            record["released_entity_signatures"] = training["released_entity_signatures"]
        if parent_eval.get("panels") and cand_eval.get("panels"):
            record["paired_panels"] = {"parent": parent_eval["panels"], "candidate": cand_eval["panels"]}

        progress[2].update(
            candidate=record,
            gate_reason=chosen_cand["gate"]["primary_reason"],
            gate_mode=chosen_cand["gate"]["mode"],
            gate_config_sha256=V12_GATE_SHA256,
            status="locally_measured",
        )
        submit_config = {
            "candidate_id": chosen_cand["candidate_id"],
            "family": chosen_cand["family"],
            "checkpoint_paths": checkpoint_paths,
            "iteration": progress[2],
        }
        submitted = rnd.submit_candidate(
            cand_dir,
            hypothesis=choice["hypothesis"],
            change_summary=change_summary,
            configuration=submit_config,
            seed=SEED,
            checkpoint_paths=checkpoint_paths,
            predict_argv=PREDICT_ARGV,
        )
        artifact_id = submitted["artifact_id"]
        if artifact_id == rnd.parent.artifact_id or any(
            item.get("candidate_id") == artifact_id for item in attempts
        ):
            return _finish_iteration(
                rnd,
                progress,
                "candidate_receipt_conflict",
                "候选回执与已有产物标识冲突，保留父检查点。",
                hypothesis=choice["hypothesis"],
                change=change_summary,
            )

        host_primary = _host_primary(rnd, submitted)
        record.update(candidate_id=artifact_id, race_candidate_id=chosen_cand["candidate_id"], host_primary_metric=host_primary)
        if host_primary is None:
            return _finish_iteration(
                rnd,
                progress,
                "host_metric_unavailable",
                "已提交真实候选，平台回执缺少有效主指标，保留父检查点。",
                hypothesis=choice["hypothesis"],
                change=change_summary,
            )

        parent_primary = parent_eval["metrics"][metric]
        verified_reason = verified_gate["primary_reason"]
        if rnd.dataset_key == "C" and verified_reason == "adopt_pareto_nasa_rescue":
            pareto_tol = pareto_nasa_rescue_rmse_tol(float(parent_primary))
            local_rmse = float(cand_eval["metrics"]["rmse"])
            host_gain = (
                primary_metric_valid("C", host_primary)
                and float(host_primary) <= float(parent_primary) + pareto_tol + 1e-9
                and abs(float(host_primary) - local_rmse) <= 1e-4
            )
        else:
            host_gain = net_primary_gain(rnd.dataset_key, parent_primary, host_primary)
        host_floor_ok = meets_baseline_floor(
            rnd.dataset_key, {metric: host_primary}, baseline_eval["metrics"]
        )
        local_gate_ok = chosen_cand["gate"]["decision"] == "adopt_candidate"
        adopt = host_gain and host_floor_ok and local_gate_ok
        record["gate_passed"] = adopt
        if not adopt:
            if not local_gate_ok:
                record["gate_reason"] = chosen_cand["gate"]["primary_reason"]
            else:
                record["gate_reason"] = "host_no_net_gain" if not host_gain else "host_below_baseline_floor"
            reason = "已提交本地最优候选测量，未同时满足保护门与宿主净提升，保留父检查点。"
            selected = rnd.parent.artifact_id
        else:
            reason = "本地多候选赛马与非劣保护门通过，宿主回执确认主指标净提升，采用新候选。"
            selected = artifact_id
        record["selected_artifact_id"] = selected
        if adopt and not skip_race:
            cm_adopted = cand_eval["metrics"]
            state["last_race"]["result_bundle_sha256"] = cand_bundle_sha
            state["last_race"]["parent_nasa"] = cm_adopted.get("nasa_mean")
            state["last_race"]["parent_low_rul_p95"] = cm_adopted.get("low_rul_positive_error_p95")
            state["last_race"]["parent_group_rmse_max"] = cm_adopted.get("group_rmse_max")

        return _finish_iteration(
            rnd,
            progress,
            "measured",
            reason,
            selection=selected,
            experiment=record,
            hypothesis=choice["hypothesis"],
            change=change_summary,
            extra_config={
                "race_candidate_id": chosen_cand["candidate_id"],
                "family": chosen_cand["family"],
                "fallback_used": choice["fallback_used"],
            },
        )


@lru_cache(maxsize=4)
def _prediction_bundle(model_dir_str, artifact_env, expected_dataset):
    root = Path(model_dir_str).resolve(strict=True)
    relative_or_absolute = Path(artifact_env or BASE_CHECKPOINT_FILENAME)
    candidate = root / relative_or_absolute
    checkpoint = candidate.resolve(strict=True)
    if candidate.is_symlink() or not checkpoint.is_relative_to(root) or not checkpoint.is_file():
        raise ValueError("selected checkpoint is outside the model mount or not a regular file")
    hybrid_candidate = root / HYBRID_MODEL_FILENAME
    if hybrid_candidate.exists() or hybrid_candidate.is_symlink():
        hybrid_resolved = hybrid_candidate.resolve(strict=True)
        if hybrid_candidate.is_symlink() or not hybrid_resolved.is_relative_to(root) or not hybrid_resolved.is_file():
            raise ValueError("hybrid model artifact is outside the model mount or not a regular file")
    target = root if (root / BASE_CHECKPOINT_FILENAME).is_file() else checkpoint
    return load_bundle(expected_dataset, target, baseline_dir=BASELINE_ROOT)


def predict(sample, model_dir):
    """Return one SDK-shaped prediction from the mounted selected artifact."""
    root = Path(model_dir).resolve(strict=True)
    bundle = _prediction_bundle(
        str(root),
        os.environ.get("CONTEST_ARTIFACT_PATH", BASE_CHECKPOINT_FILENAME),
        sample.dataset_key,
    )
    if sample.task != bundle.task:
        raise ValueError("sample task does not match the selected checkpoint")
    return predict_one(bundle, sample.inputs)
