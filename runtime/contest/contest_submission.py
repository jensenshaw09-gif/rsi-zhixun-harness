"""Official contest_harness 1.0.4 boundary for the frozen industrial trainer."""

from collections import Counter
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from trainer_harness.evaluation.api import (
    CLASSES, POLICY, gate, primary_gain_met, primary_metric_valid, regression_metrics,
)
from trainer_harness.evaluation.c_tail import protect_c_tail, tail_metrics
from trainer_harness.evaluation.public_regression import PUBLIC_REGRESSION_MIN_ROWS, public_regression_gate
from trainer_harness.executor.api import execute_under_host_limits
from trainer_harness.executor.checkpoint import BASELINES, checkpoint_metadata, inspect, sha256
from trainer_harness.executor.cmapss_features import cached_cmapss_flatten
from trainer_harness.executor.c_residual import load_c_checkpoint
from trainer_harness.executor.predict_worker import validate_payload
from trainer_harness.executor.public_curriculum import curriculum_training
from trainer_harness.executor.train import PACKS
from trainer_harness.planner.adapter import SYSTEM, validate_action
from trainer_harness.planner.v9_decision import (
    SYSTEM as RECIPE_SYSTEM, compact_experiment, parse_choice, parse_model_json, recipe_id, should_pause,
)


TASKS = ("classification", "regression")
CONTRACTS = {"A": ("classification", "macro_f1", "higher"),
             "B": ("regression", "rmse", "lower"),
             "C": ("regression", "rmse", "lower")}
REGRESSION_UNITS = {"B": "minutes", "C": "cycles"}
ENTITY_FIELDS = {"B": ("bearing",), "C": ("source_subset", "unit")}
PREDICT_ARGV = ("python3", "/app/harness.py", "predict")
BASELINE_ROOT = Path("/opt/official-baselines")
WORKSPACE = Path("/workspace")
SEED = 42
MAX_PROJECTION_BYTES = 128 * 1024 * 1024
MINIMUM_ATTEMPTS = 3
MAXIMUM_ATTEMPTS = 10
ITERATION_STATE_FILE = "contest-iterations.json"
ITERATION_WALL_CAP = 60
ITERATION_UPLOAD_RESERVE = 10
ACTION_FIELDS = ("extra_epochs", "learning_rate_multiplier", "batch_size")
ALTERNATE_RECIPES = {
    "A": ((1, 0.3, 128), (3, 0.3, 128), (1, 1, 64), (1, 0.1, 128)),
    "B": ((1, 0.1, 128), (1, 0.3, 64), (3, 0.1, 128)),
    "C": ((1, 0.3, 256), (1, 0.1, 128), (1, 0.1, 256)),
}


class InvalidRecipeReply(ValueError):
    pass


def _setting(key, default, options):
    value = os.environ.get(key, default)
    if value not in options:
        raise ValueError("unsupported local experiment setting: " + key)
    return value


def _enabled(key, default="0"):
    return _setting(key, default, ("0", "1")) == "1"


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


@lru_cache(maxsize=len(PACKS))
def _baseline(dataset):
    directory = BASELINE_ROOT / PACKS[dataset] / "baselines"
    namespace = f"_contest_baseline_{dataset}"
    spec = importlib.util.spec_from_file_location(namespace, directory / "__init__.py",
                                                 submodule_search_locations=[str(directory)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[namespace] = package
    spec.loader.exec_module(package)
    return (importlib.import_module(f"{namespace}.model").Model,
            importlib.import_module(f"{namespace}.predict").predict)


def _model_payload(dataset, model, inputs):
    payload = _baseline(dataset)[1](model, inputs)
    validate_payload(dataset, payload)
    if dataset == "A":
        scores = payload["outputs"]
        winner = max(range(len(scores)), key=lambda index: scores[index]["score"])
        top = scores[winner]["score"]
        # NumPy argmax selects the first tied class. Retain that decision and
        # produce a unique maximum, as the SDK's classification contract requires.
        for index, item in enumerate(scores):
            if index != winner and item["score"] == top:
                item["score"] = math.nextafter(top, 0.0)
    return payload


def _parent(rnd):
    paths = rnd.parent.descriptor["checkpoint_paths"]
    if len(paths) != 1:
        raise ValueError("expected one declared industrial checkpoint")
    parent = rnd.parent.path(paths[0])
    identity = inspect(parent, rnd.dataset_key)
    if identity["sha256"] != rnd.parent.checkpoint_sha256.removeprefix("sha256:"):
        raise ValueError("parent checkpoint digest does not match the start frame")
    if rnd.round_index == 1 and identity["sha256"] != BASELINES[rnd.dataset_key]:
        raise ValueError("first round requires the frozen official baseline")
    return parent, identity


def _public_entity(row, fields):
    meta = row.get("meta")
    if not isinstance(meta, dict):
        return None
    values = tuple(meta.get(field) for field in fields)
    if any(type(value) not in (str, int) or not str(value).strip() for value in values):
        return None
    return tuple(str(value).strip() for value in values)


def _projection(rows, path, dataset, *, validation=False):
    task = CONTRACTS[dataset][0]
    fields = ENTITY_FIELDS.get(dataset)
    seen = set()
    support = Counter()
    entities = set()
    missing_entities = 0
    byte_count = 0
    with path.open("xb") as stream:
        for row in rows:
            identity = row["id"]
            answer = row["answer"]
            if not identity or identity in seen or not isinstance(row["inputs"], (dict, list)):
                raise ValueError("invalid or duplicate public sample")
            if task == "classification":
                if not isinstance(answer, str) or answer not in CLASSES:
                    raise ValueError("invalid public class label")
                support[answer] += 1
            elif type(answer) not in (int, float) or not math.isfinite(answer) or answer < 0:
                raise ValueError("invalid public regression target")
            if fields is not None:
                entity = _public_entity(row, fields)
                if entity is None:
                    missing_entities += 1
                else:
                    entities.add(entity)
            seen.add(identity)
            line = (_encode({"id": identity, "inputs": row["inputs"], "answer": answer}) + "\n").encode()
            byte_count += len(line)
            if byte_count > MAX_PROJECTION_BYTES:
                raise ValueError("public projection exceeds the frozen baseline file limit")
            stream.write(line)
    manifest = {"path": str(path), "sha256": sha256(path), "rows": len(seen),
                "entity_count": len(entities) if validation and fields is not None and not missing_entities else None,
                "known_entities": len(entities), "missing_entity_rows": missing_entities}
    if not validation and fields is not None and entities and not missing_entities:
        manifest["released_entity_signatures"] = sorted(
            hashlib.sha256(_encode(entity).encode()).hexdigest()[:16] for entity in entities
        )
    return manifest, seen, dict(support)


def _classification_evidence(dataset, checkpoint, selection):
    model = _baseline(dataset)[0].load(checkpoint)
    expected = Counter()
    predicted = Counter()
    true_positive = Counter()
    digest = hashlib.sha256()
    with Path(selection["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            scores = _model_payload(dataset, model, row["inputs"])["outputs"]
            prediction = max(scores, key=lambda item: item["score"])["label"]
            label = row["answer"]
            expected[label] += 1
            predicted[prediction] += 1
            if label == prediction:
                true_positive[label] += 1
            digest.update((_encode({"id": row["id"], "outputs": scores}) + "\n").encode())
    support = {label: expected[label] for label in CLASSES}
    class_f1 = {label: 2 * true_positive[label] / max(1, expected[label] + predicted[label])
                for label in CLASSES}
    return {"checkpoint_sha256": sha256(checkpoint), "prediction_sha256": digest.hexdigest(),
            "selection_sha256": selection["sha256"], "rows": selection["rows"], "task_id": dataset,
            "status": "ok", "label_status": "available", "units": "class", "entity_count": None,
            "support": support, "metrics": {"macro_f1": sum(class_f1.values()) / len(CLASSES),
                                             "accuracy": sum(true_positive.values()) / selection["rows"],
                                             "class_f1": class_f1}}


@lru_cache(maxsize=1)
def _cmapss_validation(path, expected_sha):
    model_class, _ = _baseline("C")
    package = model_class.__module__.rsplit(".", 1)[0]
    data = importlib.import_module(f"{package}.data")
    original_flatten = data.flatten
    data.flatten = cached_cmapss_flatten(original_flatten)
    try:
        window = data.read_dataset(path, "regression")
    finally:
        data.flatten = original_flatten
    if window["sha256"] != "sha256:" + expected_sha:
        raise ValueError("public validation projection differs from its manifest")
    return window


def _regression_evidence(dataset, checkpoint, selection):
    model_class, _ = _baseline(dataset)
    model = load_c_checkpoint(checkpoint, model_class) if dataset == "C" else model_class.load(checkpoint)
    digest = hashlib.sha256()
    if dataset == "C":
        window = _cmapss_validation(selection["path"], selection["sha256"])
        if window["paths"] != model.meta["paths"]:
            raise ValueError("public validation feature schema differs from checkpoint")
        answers, predictions = window["y"], model.predict(window["x"])
        if not np.isfinite(predictions).all() or (predictions < 0).any():
            raise ValueError("invalid public regression predictions")
        for identity, value in zip(window["ids"], predictions, strict=True):
            digest.update((_encode({"id": identity, "outputs": {"value": float(value)}}) + "\n").encode())
    else:
        answers, predictions = [], []
        with Path(selection["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                outputs = _model_payload(dataset, model, row["inputs"])["outputs"]
                predictions.append(outputs["value"])
                answers.append(row["answer"])
                digest.update((_encode({"id": row["id"], "outputs": outputs}) + "\n").encode())
    if not len(answers) or len(answers) != selection["rows"]:
        raise ValueError("public validation row count mismatch")
    entities = selection.get("entity_count")
    evidence = {"checkpoint_sha256": sha256(checkpoint), "prediction_sha256": digest.hexdigest(),
                "selection_sha256": selection["sha256"], "rows": selection["rows"], "task_id": dataset,
                "status": "ok", "label_status": "available", "units": REGRESSION_UNITS[dataset],
                "entity_count": entities, "support": {"rows": len(answers), "entities": entities},
                "metrics": regression_metrics(dataset, predictions, answers)}
    if dataset == "C" and _enabled("HARN_V9_C_TAIL", "1"):
        evidence["metrics"].update(tail_metrics(predictions, answers))
    if entities is None and len(answers) >= POLICY["minimum_rows"]:
        # The read order is identical for both checkpoints. Row IDs are not used to form panels.
        evidence["panels"] = [
            {"rows": len(answers[offset::2]),
             "metrics": regression_metrics(dataset, predictions[offset::2], answers[offset::2])}
            for offset in (0, 1)
        ]
    return evidence


def _public_evidence(dataset, checkpoint, selection):
    if CONTRACTS[dataset][0] == "classification":
        return _classification_evidence(dataset, checkpoint, selection)
    return _regression_evidence(dataset, checkpoint, selection)


def _model(rnd, instruction, context):
    return rnd.model([{"role": "system", "content": instruction},
                      {"role": "user", "content": _encode(context)}],
                     max_tokens=min(1024, rnd.max_output_tokens), temperature=0,
                     enable_thinking=False)


def _finish(rnd, selection, reason, *, hypothesis="保守续训并保护公开验证表现。",
            change="保留当前检查点。", configuration=None):
    rnd.finish(selected_artifact_id=selection, hypothesis=hypothesis, change_summary=change,
               reason=reason, configuration=configuration or {}, seed=SEED,
               history_ids=list(rnd.history_ids), model_call_ids=list(rnd.call_ids))


def _remaining_wall(rnd, timestamp):
    limit = rnd.wall_seconds if rnd.wall_seconds is not None else 120
    return limit - (time.monotonic() - timestamp)


def _train_candidate(rnd, parent, identity, training, selection, action, timestamp, root, *, wall_cap=120):
    # Leave room for public validation, candidate upload and round acknowledgement.
    wall_seconds = min(wall_cap, _remaining_wall(rnd, timestamp) - 30)
    if wall_seconds < 5:
        return None
    action_id = f"sdk-{rnd.dataset_key}-{rnd.round_index}"
    spec = {"schema_version": 1, "task_id": rnd.dataset_key, "round_id": rnd.round_index,
            "from_baseline": rnd.round_index == 1, "candidate_id": action_id, "attempt_id": action_id,
            "source_root": str(BASELINE_ROOT), "python_executable": sys.executable,
            "parent_checkpoint": str(parent), "parent_checkpoint_sha256": identity["sha256"],
            "train_manifest": training, "selection_manifest": selection,
            "extra_epochs": action["extra_epochs"], "learning_rate_multiplier": action["learning_rate_multiplier"],
            "batch_size": action["batch_size"],
            "cached_cmapss_paths": rnd.dataset_key == "C",
            "budget": {"wall_seconds": wall_seconds, "cpu_seconds": wall_seconds,
                       "memory_bytes": 2 * 1024**3, "disk_bytes": 128 * 1024**2}}
    policy = action.get("training_policy", "baseline")
    if policy == "c_condition_residual":
        spec["c_residual"] = True
    elif policy != "baseline":
        spec["training_policy"] = policy
    return execute_under_host_limits(spec, str(root / "industrial"))


def _restore_history_experiments(rnd, history):
    """Use completed SDK records only when they still contain this harness's measurement."""
    records = []
    for entry in history:
        configuration = entry.get("configuration")
        iteration = configuration.get("iteration") if isinstance(configuration, dict) else None
        if not isinstance(iteration, dict) or iteration.get("status") != "measured":
            continue
        experiment = iteration.get("candidate")
        if not isinstance(experiment, dict) or not entry.get("selected_artifact_id"):
            continue
        action = experiment.get("action")
        index, candidate = experiment.get("round"), experiment.get("candidate_id")
        initial, final = experiment.get("parent_steps"), experiment.get("candidate_steps")
        if (type(index) is not int or not 0 < index < rnd.round_index
                or not isinstance(candidate, str) or not candidate
                or entry["selected_artifact_id"] != experiment.get("selected_artifact_id")
                or not primary_metric_valid(rnd.dataset_key, experiment.get("host_primary_metric"))
                or type(initial) is not int or type(final) is not int or not 0 <= initial < final
                or not isinstance(action, dict) or any(type(action.get(key)) not in (int, float) for key in ACTION_FIELDS)
                or any(not isinstance(experiment.get(key), str) or len(experiment[key]) != 64
                       or any(char not in "0123456789abcdef" for char in experiment[key])
                       for key in ("parent_sha256", "candidate_sha256", "train_sha256", "validation_sha256"))
                or experiment["parent_sha256"] == experiment["candidate_sha256"]):
            continue
        try:
            _encode(experiment)
        except (TypeError, ValueError):
            continue
        records.append(dict(experiment))
    if (len(records) > MAXIMUM_ATTEMPTS or len({item["round"] for item in records}) != len(records)
            or len({item["candidate_id"] for item in records}) != len(records)):
        return []
    records.sort(key=lambda item: item["round"])
    for entry in records[:-1]:
        entry.pop("released_entity_signatures", None)
    return records


def _iteration_progress(rnd, root, history):
    directory = root / "iteration-state"
    source = Path(rnd.state_path) if rnd.state_path else None
    # An omitted or genuinely missing mount is recoverable. Keep the SDK's checks on
    # a present mount, including symlinks, file types and the safety of copied paths.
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
        return path, dict(expected, run_id=run_id, experiments=records), origin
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
        if (type(index) is not int or not previous_round < index < rnd.round_index
                or not isinstance(candidate, str) or not candidate or candidate in candidate_ids
                or not primary_metric_valid(rnd.dataset_key, record.get("host_primary_metric"))):
            raise ValueError("invalid experiment state identity or measurement")
        previous_round = index
        candidate_ids.add(candidate)
    _encode(state)
    return path, state, "mounted"


def _seen_recipes(attempts, parent_sha, train_sha, policy="baseline", *, across_releases=False):
    return {tuple(action[key] for key in ACTION_FIELDS) for record in attempts
            if (across_releases or (record.get("parent_sha256") == parent_sha
                                    and record.get("train_sha256") == train_sha
                                    and record.get("training_policy", "baseline") == policy))
            and isinstance(action := record.get("action"), dict)
            and all(type(action.get(key)) in (int, float) for key in ACTION_FIELDS)}


def _preferred_recipe(dataset, attempts, seen):
    # Retain the low-rate recipe when the host supplies new training rows or a new parent.
    # A gives its first two measured releases one pass before increasing the exposure.
    epochs = 3 if dataset == "A" and len(attempts) >= 2 else 1
    for recipe in ((epochs, 0.3, 128), *ALTERNATE_RECIPES[dataset]):
        if recipe not in seen:
            return dict(zip(ACTION_FIELDS, recipe))
    return None


def _save_iterations(rnd, path, state):
    payload = (_encode(state) + "\n").encode("utf-8")
    existing_bytes = sum(item.stat().st_size for item in path.parent.rglob("*") if item != path and item.is_file())
    if (len(payload) > 64 * 1024 or any(len(payload) + existing_bytes > rnd.limits.get(key, 512 * 1024**2)
                                       for key in ("state_bytes", "state_upload_bytes_per_round"))):
        return False
    path.write_bytes(payload)
    rnd.save_state(path.parent)
    return True


def _finish_iteration(rnd, progress, status, reason, *, action=None, selection=None,
                      experiment=None, change="保留当前检查点。"):
    path, state, report = progress
    if experiment is not None:
        if state["experiments"]:
            state["experiments"][-1].pop("released_entity_signatures", None)
        state["experiments"].append(experiment)
    if experiment is not None or not path.exists():
        # If the host still advertises an unseen prior state, leave that copy intact.
        can_save = (rnd.limits.get("artifact_upload_protocol") == "chunked-v1"
                    and (path.exists() or not rnd.state_sha256))
        report["state_saved"] = can_save and _save_iterations(rnd, path, state)
    report.update(status=status, completed_attempts=len(state["experiments"]))
    configuration = {key: action[key] for key in ACTION_FIELDS} if action is not None else {}
    if action is not None and "recipe_id" in action:
        configuration.update(recipe_id=action["recipe_id"], training_policy=action["training_policy"],
                             evidence_refs=action["evidence_refs"])
    configuration["iteration"] = report
    kwargs = {"hypothesis": action["hypothesis"]} if action is not None else {}
    return _finish(rnd, selection or rnd.parent.artifact_id, reason, change=change,
                   configuration=configuration, **kwargs)


def _host_primary(rnd, submitted):
    metric_name = CONTRACTS[rnd.dataset_key][1]
    summary = submitted.get("summary")
    metrics = summary.get("metrics") if isinstance(summary, dict) else None
    primary = metrics.get(metric_name) if isinstance(metrics, dict) else None
    return primary if primary_metric_valid(rnd.dataset_key, primary) else None


def _model_adopts(rnd, decision, parent_evidence, candidate_evidence, primary):
    _, metric_name, direction = CONTRACTS[rnd.dataset_key]
    parent_primary = parent_evidence["metrics"][metric_name]
    host_passed = primary_gain_met(rnd.dataset_key, parent_primary, primary)
    improvement = primary - parent_primary if direction == "higher" else parent_primary - primary
    context = {"gate": decision["primary_reason"], "parent_public_metrics": parent_evidence["metrics"],
               "candidate_public_metrics": candidate_evidence["metrics"],
               "platform_candidate_metric": {metric_name: primary},
               "same_window_checks": {
                   "public_protections_passed": decision["decision"] == "adopt_candidate",
                   "host_gain_passed": host_passed, "metric": metric_name, "direction": direction,
                   "parent": parent_primary, "host_candidate": primary, "absolute_improvement": improvement,
               }}
    if decision.get("mode") == "public_rows":
        context["paired_public_panels"] = {"parent": parent_evidence["panels"], "candidate": candidate_evidence["panels"]}
    reply = _model(rnd, 'Choose the checkpoint with stronger same-window evidence. The host has already '
                         'checked the primary gain and public protections. When both checks passed, '
                         'choose "candidate" unless the supplied evidence has a concrete unresolved risk. '
                         'When either check failed, choose "keep". Return only {"selection":"keep"} '
                         'or {"selection":"candidate"}.', context)
    try:
        choice = parse_model_json(reply.text)
    except ValueError:
        return False
    return choice == {"selection": "candidate"} and host_passed


def _measure_iteration(rnd, candidate, trained, parent_evidence, candidate_evidence,
                       action, training, progress, decision, timestamp):
    _, state, report = progress
    record = {"round": rnd.round_index, "parent_sha256": parent_evidence["checkpoint_sha256"],
              "candidate_sha256": candidate_evidence["checkpoint_sha256"],
              "train_sha256": training["sha256"], "training_rows": training["rows"],
              "validation_sha256": parent_evidence["selection_sha256"],
              "parent_steps": trained["initial_steps"], "candidate_steps": trained["final_steps"],
              "action": {key: action[key] for key in ACTION_FIELDS},
              "hypothesis": action["hypothesis"], "expected_evidence": action["expected_evidence"],
              "parent_metrics": parent_evidence["metrics"], "candidate_metrics": candidate_evidence["metrics"]}
    record.update(recipe_id=action.get("recipe_id"), training_policy=action.get("training_policy", "baseline"),
                  evidence_refs=action.get("evidence_refs", []), gate_reason=decision["primary_reason"],
                  released_train_rows=training.get("released_rows", training["rows"]),
                  released_train_sha256=training.get("released_train_sha256", training["sha256"]))
    # Do not repeat hundreds of entity IDs in the model context or mounted state.
    # A later release can compare explicit membership against the prior unique set.
    if training.get("released_entity_signatures"):
        record["released_entity_signatures"] = training["released_entity_signatures"]
    observed = trained.get("resources") or {}
    record["cost"] = {key: observed.get(key) for key in ("cpu_seconds", "wall_seconds")}
    if decision.get("mode") == "public_rows" and "panels" in parent_evidence and "panels" in candidate_evidence:
        record["paired_panels"] = {"parent": parent_evidence["panels"], "candidate": candidate_evidence["panels"]}
    report.update(candidate=record, gate_reason=decision["primary_reason"], gate_mode=decision.get("mode", "frozen"),
                  gate_config_sha256=decision["gate_config_sha256"])
    remaining = _remaining_wall(rnd, timestamp)
    report["remaining_wall_seconds_before_upload"] = round(remaining, 3)
    if remaining < ITERATION_UPLOAD_RESERVE:
        return _finish_iteration(rnd, progress, "budget_unavailable", "已完成本地配对测量，剩余时间不足以提交候选，保留父检查点。",
                                 action=action, change="完成真实续训和本地配对测量。")
    change = "从已核验父检查点续训并提交候选测量。"
    report["status"] = "locally_measured"
    submitted = rnd.submit_candidate(candidate.parent, hypothesis=action["hypothesis"], change_summary=change,
                                     configuration=dict(record["action"], iteration=report), seed=SEED,
                                     checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV)
    candidate_id = submitted["artifact_id"]
    if candidate_id == rnd.parent.artifact_id or any(item["candidate_id"] == candidate_id for item in state["experiments"]):
        return _finish_iteration(rnd, progress, "candidate_receipt_conflict", "候选回执与已有产物标识冲突，保留父检查点。",
                                 action=action, change=change)
    primary = _host_primary(rnd, submitted)
    record.update(candidate_id=candidate_id, host_primary_metric=primary)
    if primary is None:
        return _finish_iteration(rnd, progress, "host_metric_unavailable", "已提交真实候选，平台回执缺少有效主指标，保留父检查点。",
                                 action=action, change=change)

    metric_name = CONTRACTS[rnd.dataset_key][1]
    adopt = False
    record["gate_passed"] = (
        decision["decision"] == "adopt_candidate"
        and primary_gain_met(rnd.dataset_key, parent_evidence["metrics"][metric_name], primary)
    )
    if decision["decision"] != "adopt_candidate":
        reason = "平台已测量真实候选，原保护门要求保留父检查点。" + decision["primary_reason"]
    elif not primary_gain_met(rnd.dataset_key, parent_evidence["metrics"][metric_name], primary):
        record["gate_reason"] = "host_primary_gain_too_small"
        reason = "平台已测量真实候选，公开主指标增益未达原门槛，保留父检查点。"
    else:
        adopt = _model_adopts(rnd, decision, parent_evidence, candidate_evidence, primary)
        reason = ("平台测量和原保护门满足采用条件，模型回复选择候选。" if adopt else
                  "平台已测量真实候选，模型回复未选择候选，保留父检查点。")
    selected = candidate_id if adopt else rnd.parent.artifact_id
    record["selected_artifact_id"] = selected
    return _finish_iteration(rnd, progress, "measured", reason, action=action, selection=selected,
                             experiment=record, change=change)


def _consider_candidate(rnd, root, timestamp, parent, identity, training, selection, action, *, progress=None):
    current = rnd.parent.artifact_id
    configuration = {key: action[key] for key in ACTION_FIELDS}
    row_fallback = rnd.dataset_key in ENTITY_FIELDS and "entity_count" in selection and selection["entity_count"] is None
    train_limits = {"wall_cap": ITERATION_WALL_CAP} if progress is not None or row_fallback else {}
    trained = _train_candidate(rnd, parent, identity, training, selection, action, timestamp, root, **train_limits)
    if trained is None or trained["status"] != "completed":
        print("industrial outcome:", None if trained is None else trained["error"], file=sys.stderr)
        if progress is not None:
            if trained is None or trained["status"] == "budget_exceeded":
                return _finish_iteration(rnd, progress, "budget_unavailable", "本轮续训预算不足，保留父检查点。", action=action)
            return _finish_iteration(rnd, progress, "training_failed", "续训或检查点校验失败，保留父检查点。", action=action)
        return _finish(rnd, current, "训练时间不足，或训练与检查点校验未通过。",
                       hypothesis=action["hypothesis"], configuration=configuration)

    candidate = Path(trained["checkpoint_path"])
    try:
        parent_evidence = _public_evidence(rnd.dataset_key, parent, selection)
        candidate_evidence = _public_evidence(rnd.dataset_key, candidate, selection)
    except (OSError, ValueError, OverflowError) as error:
        print("public validation failed:", type(error).__name__, file=sys.stderr)
        if progress is not None:
            return _finish_iteration(rnd, progress, "public_measurement_failed", "续训已完成，公开配对指标无法核验，保留父检查点。",
                                     action=action, change="完成真实续训。")
        return _finish(rnd, current, "公开验证证据无法核验，保留父模型。",
                       hypothesis=action["hypothesis"], configuration=configuration)
    checks = {
        "artifact_valid": True, "data_legal": True, "selection_legal": True, "budget_ok": True,
    }
    if row_fallback:
        decision = public_regression_gate(rnd.dataset_key, parent_evidence, candidate_evidence, checks)
    else:
        decision = gate(rnd.dataset_key, parent_evidence, candidate_evidence, checks, POLICY)
    if rnd.dataset_key == "C" and _enabled("HARN_V9_C_TAIL", "1"):
        decision = protect_c_tail(decision, parent_evidence, candidate_evidence)
    if progress is not None:
        return _measure_iteration(rnd, candidate, trained, parent_evidence, candidate_evidence,
                                  action, training, progress, decision, timestamp)
    if decision["decision"] != "adopt_candidate":
        if decision.get("mode") == "public_rows":
            configuration.update(gate_mode="public_rows", gate_reason=decision["primary_reason"],
                                 gate_config_sha256=decision["gate_config_sha256"])
        return _finish(rnd, current, "公开验证保护门要求保留父模型。" + decision["primary_reason"],
                       hypothesis=action["hypothesis"], configuration=configuration)

    change = "从已核验父检查点继续相同 CPU 模型训练，保持 Adam 状态、归一化和随机种子。"
    if decision.get("mode") == "public_rows":
        configuration.update(gate_mode="public_rows", gate_config_sha256=decision["gate_config_sha256"])
        configuration["paired_public_panels"] = {"parent": parent_evidence["panels"], "candidate": candidate_evidence["panels"]}
    submitted = rnd.submit_candidate(candidate.parent, hypothesis=action["hypothesis"],
                                     change_summary=change, configuration=configuration, seed=SEED,
                                     checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV)
    primary = _host_primary(rnd, submitted)
    if primary is None:
        return _finish(rnd, current, "候选已提交测量，回执未提供可用于比较的主指标。",
                       hypothesis=action["hypothesis"], configuration=configuration)

    if not _model_adopts(rnd, decision, parent_evidence, candidate_evidence, primary):
        return _finish(rnd, current, "最终模型回执或平台公开主指标未满足候选采用条件。",
                       hypothesis=action["hypothesis"], configuration=configuration)
    return _finish(rnd, submitted["artifact_id"], "平台公开主指标和本地保护门均满足阈值，模型回复选择候选。",
                   hypothesis=action["hypothesis"], change=change, configuration=configuration)


def _training_policy(rnd):
    if rnd.dataset_key == "A" and rnd.round_index <= 6 and _enabled("HARN_V9_A_WEIGHTED"):
        return "a_weighted_ce"
    if rnd.dataset_key == "B" and _enabled("HARN_V9_B_L2"):
        return "b_l2"
    if rnd.dataset_key == "C" and _enabled("HARN_V9_C_RESIDUAL"):
        return "c_condition_residual"
    return "baseline"


def _recipe_choice(rnd, context, recipe, policy, seen, required, attempts):
    values = tuple(recipe[key] for key in ACTION_FIELDS)
    options = [values]
    if not required:
        options.extend(item for item in ALTERNATE_RECIPES[rnd.dataset_key] if item not in seen)
    recipes = {
        recipe_id(item, policy): {**dict(zip(ACTION_FIELDS, item)), "training_policy": policy}
        for item in options
    }
    evidence_refs = ["current_release"]
    previous = compact_experiment(attempts[-1] if attempts else None)
    if previous is not None:
        evidence_refs.append(previous["candidate_id"])
    context.update(previous_experiment=previous, iteration_plan={
        "number": len(attempts) + 1, "target": MINIMUM_ATTEMPTS, "required": required,
        "preferred_recipe_id": recipe_id(values, policy), "permitted_recipes": recipes,
        "evidence_refs": evidence_refs,
    })
    instruction = RECIPE_SYSTEM
    if required:
        instruction += (' A required experiment measures the preferred_recipe_id without committing to adoption. '
                        'Choose that recipe even if the previous candidate was rejected. '
                        'Use keep only if a concrete blocker prevents this measurement.')
    reply = _model(rnd, instruction, context)
    try:
        return parse_choice(reply.text, recipes, evidence_refs)
    except ValueError as exc:
        raise InvalidRecipeReply("invalid recipe reply") from exc


def _iteration_round(rnd, root, timestamp, parent, identity, training, selection, context, progress):
    _, state, _ = progress
    attempts = state["experiments"]
    required = len(attempts) < MINIMUM_ATTEMPTS
    planner = _enabled("HARN_V9_PLANNER", "1")
    policy = _training_policy(rnd)
    # Explore distinct recipes during the initial measurement quota, even on new releases.
    seen = _seen_recipes(attempts, identity["sha256"], training["sha256"], policy,
                         across_releases=planner and required)
    preferred = _preferred_recipe(rnd.dataset_key, attempts, seen)
    if (planner and rnd.dataset_key == "C" and rnd.round_index == 1
            and identity["sha256"] == BASELINES["C"] and _remaining_wall(rnd, timestamp) >= 40):
        # The same-parent stage screen and whole-engine holdout favored this ordinary recipe.
        preferred = dict(zip(ACTION_FIELDS, (3, 0.3, 128)))
    elif rnd.dataset_key == "C" and "curriculum" in training:
        low_cost = (1, 0.1, 128)
        initial = identity["sha256"] == BASELINES["C"]
        # Retain the normal 30 second reserve for evidence, upload and finish.
        enough_time = _remaining_wall(rnd, timestamp) >= 40
        options = ((5, 1, 128), low_cost) if initial and enough_time else (low_cost,)
        preferred = next((dict(zip(ACTION_FIELDS, action)) for action in options if action not in seen), preferred)
    recipe = preferred
    if rnd.limits.get("artifact_upload_protocol") != "chunked-v1":
        skip = ("upload_unavailable", "宿主未声明分块上传能力，本轮保留已核验的父检查点。")
    elif not training["rows"]:
        skip = ("empty_training", "公开训练集为空，保留父检查点。")
    elif selection["rows"] < POLICY["minimum_rows"]:
        skip = ("insufficient_validation", "公开验证不足 30 行，保留父检查点。")
    elif not required and not context["protection_coverage_available"]:
        skip = ("quota_met", "三次续训测量已完成，公开验证保护覆盖不足，保留父检查点。")
    elif len(attempts) >= MAXIMUM_ATTEMPTS:
        skip = ("schedule_complete", "已完成本数据集的续训实验计划，保留当前检查点。")
    elif planner and rnd.dataset_key in ENTITY_FIELDS and should_pause(attempts, identity["sha256"], training):
        skip = ("await_new_evidence", "两次候选未达保护门，当前释放范围尚无充分新增证据。")
    elif _remaining_wall(rnd, timestamp) < 35:
        skip = ("budget_unavailable", "本轮续训预算不足，保留父检查点。")
    elif recipe is None:
        skip = ("recipes_exhausted", "本父检查点与训练投影的推荐配方均已测量，保留父检查点。")
    else:
        skip = None

    if skip is not None:
        if planner:
            _model(rnd, RECIPE_SYSTEM + ' Only "keep" is authorized in this round.', {
                "task_id": rnd.dataset_key, "round": rnd.round_index, "iteration_stop": skip[0],
                "iteration_plan": {"permitted_recipes": {}, "evidence_refs": []},
            })
        else:
            _model(rnd, SYSTEM + " Only keep is authorized for this round.", dict(context, iteration_stop=skip[0]))
        return _finish_iteration(rnd, progress, *skip)

    if planner:
        try:
            action = _recipe_choice(rnd, context, recipe, policy, seen, required, attempts)
        except InvalidRecipeReply:
            return _finish_iteration(rnd, progress, "invalid_model_action", "训练师动作无效，保留父检查点。")
    else:
        context["iteration_plan"] = {"number": len(attempts) + 1, "target": MINIMUM_ATTEMPTS,
                                     "required": required, "preferred_action": recipe,
                                     "already_measured_on_this_parent_and_release": [
                                         dict(zip(ACTION_FIELDS, item)) for item in sorted(seen)
                                     ]}
        reply = _model(rnd, SYSTEM + " Prefer iteration_plan.preferred_action. For a required experiment, "
                       "use exactly that action with a testable hypothesis unless a concrete blocker requires keep. "
                       "For an optional experiment, you may choose another allowed, unmeasured action or keep. "
                       "When previous_experiment exists, cite its exact candidate_id in hypothesis or expected_evidence. "
                       "The same recipe on a new release or a new parent is a new experiment. If protection coverage "
                       "is unavailable, a measured candidate cannot replace the parent.", context)
        try:
            action = validate_action(reply.text, rnd.dataset_key)
        except ValueError:
            return _finish_iteration(rnd, progress, "invalid_model_action", "训练师动作无效，保留父检查点。")
        action["training_policy"] = policy
    if action["kind"] == "keep":
        return _finish_iteration(rnd, progress, "model_kept", "训练师选择保留父检查点。" + action["stop_reason"])
    if required and any(action[key] != value for key, value in recipe.items()):
        return _finish_iteration(rnd, progress, "invalid_model_action", "训练师动作超出本次限额参数，保留父检查点。")
    if tuple(action[key] for key in ACTION_FIELDS) in seen:
        return _finish_iteration(rnd, progress, "duplicate_experiment", "本配方已在同一父检查点和训练投影测量，保留父检查点。")
    if not planner and attempts and not any(
        attempts[-1]["candidate_id"] in action[key] for key in ("hypothesis", "expected_evidence")
    ):
        return _finish_iteration(rnd, progress, "invalid_model_action", "实验提案未引用前次候选，保留父检查点。")
    return _consider_candidate(rnd, root, timestamp, parent, identity, training, selection, action,
                               progress=progress)


def train(rnd):
    """Read one official round, gate one constrained proposal, and finish once."""
    timestamp = time.monotonic()
    task, metric, direction = CONTRACTS[rnd.dataset_key]
    if rnd.task.get("task") != task or rnd.task.get("metric", metric) != metric or rnd.task.get("metric_direction", direction) != direction:
        raise ValueError("task contract does not match the frozen industrial profile")
    parent, identity = _parent(rnd)
    history = rnd.history()
    with tempfile.TemporaryDirectory(prefix="contest-round-", dir=WORKSPACE) as directory:
        root = Path(directory)
        training, train_ids, train_support = _projection(rnd.data.training_rows(), root / "train.jsonl", rnd.dataset_key)
        selection, selection_ids, selection_support = _projection(
            rnd.data.validation_rows(), root / "validation.jsonl", rnd.dataset_key, validation=True)
        if not train_ids.isdisjoint(selection_ids):
            raise ValueError("official train and validation IDs overlap")
        released_rows = training["rows"]
        if rnd.dataset_key != "B" or _setting("HARN_V9_B_WINDOW", "curriculum",
                                               ("curriculum", "released")) == "curriculum":
            training = curriculum_training(rnd.dataset_key, training, root / "curriculum.jsonl", rnd.round_index)
        path, state, state_source = _iteration_progress(rnd, root, history)
        attempts = state["experiments"]
        progress = (path, state, {"target_attempts": MINIMUM_ATTEMPTS, "completed_attempts": len(attempts),
                                  "state_source": state_source,
                                  "training_rows": training["rows"], "validation_rows": selection["rows"],
                                  "validation_entity_count": selection["known_entities"],
                                  "validation_missing_entity_rows": selection["missing_entity_rows"],
                                  "validation_sha256": selection["sha256"],
                                  "previous_candidate_id": attempts[-1]["candidate_id"] if attempts else None})
        if "curriculum" in training:
            progress[2].update(curriculum=training["curriculum"], released_training_rows=released_rows,
                               released_training_sha256=training["released_train_sha256"])
        if task == "classification":
            coverage = all(selection_support.get(label, 0) >= POLICY["minimum_class_support"] for label in CLASSES)
        else:
            entities = selection["entity_count"]
            # Missing entities use independent row-level evidence. A known low entity count remains insufficient.
            if entities is None:
                coverage = selection["rows"] >= PUBLIC_REGRESSION_MIN_ROWS
            else:
                coverage = selection["rows"] >= POLICY["minimum_rows"] and entities >= POLICY["minimum_devices"]
        context = {"task_id": rnd.dataset_key, "task": task, "primary_metric": metric, "round": rnd.round_index,
                   "parent_epochs": identity["epochs"], "parent_steps": identity["steps"],
                   "released_train_rows": released_rows, "public_validation_rows": selection["rows"],
                   "training_class_support": train_support, "validation_class_support": selection_support,
                   "validation_entity_count": selection["entity_count"],
                   "protection_coverage_available": coverage,
                   "history_count": len(history), "recent_history_ids": [item["id"] for item in history[-5:]],
                   "previous_experiment": attempts[-1] if attempts else None}
        if "curriculum" in training:
            context["experiment_training_rows"] = training["rows"]
        if task == "regression" and selection["entity_count"] is None:
            context["protection_scope"] = "same public validation rows, paired odd/even panels, no entity inference"
        return _iteration_round(rnd, root, timestamp, parent, identity, training, selection, context, progress)


@lru_cache(maxsize=1)
def _prediction_model(checkpoint, expected_dataset):
    if expected_dataset is None:
        expected_dataset = checkpoint_metadata(checkpoint)["profile"]
    if expected_dataset not in PACKS:
        raise ValueError("checkpoint profile is unsupported")
    inspect(checkpoint, expected_dataset)
    model_class, _ = _baseline(expected_dataset)
    model = load_c_checkpoint(checkpoint, model_class) if expected_dataset == "C" else model_class.load(checkpoint)
    return expected_dataset, model


def predict(sample, model_dir):
    """Return one SDK-shaped prediction from the mounted selected checkpoint."""
    root = Path(model_dir).resolve(strict=True)
    relative_or_absolute = Path(os.environ.get("CONTEST_ARTIFACT_PATH", "checkpoint.npz"))
    candidate = root / relative_or_absolute
    checkpoint = candidate.resolve(strict=True)
    if candidate.is_symlink() or not checkpoint.is_relative_to(root) or not checkpoint.is_file():
        raise ValueError("selected checkpoint is outside the model mount or not a regular file")
    dataset, model = _prediction_model(checkpoint, sample.dataset_key)
    if sample.task != CONTRACTS[dataset][0]:
        raise ValueError("sample task does not match the selected checkpoint")
    return _model_payload(dataset, model, sample.inputs)
