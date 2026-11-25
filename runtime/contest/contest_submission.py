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
from trainer_harness.executor.api import execute_under_host_limits
from trainer_harness.executor.checkpoint import BASELINES, inspect, sha256
from trainer_harness.executor.predict_worker import validate_payload
from trainer_harness.executor.train import PACKS
from trainer_harness.planner.adapter import SYSTEM, validate_action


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
DIAGNOSTIC_ACTION = {"extra_epochs": 1, "learning_rate_multiplier": 0.3, "batch_size": 128}
DIAGNOSTIC_WALL_CAP = 60
DIAGNOSTIC_UPLOAD_RESERVE = 10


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
    fields = ENTITY_FIELDS.get(dataset) if validation else None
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
                "entity_count": len(entities) if fields is not None and not missing_entities else None,
                "known_entities": len(entities), "missing_entity_rows": missing_entities}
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
                                             "class_f1": class_f1}}


def _regression_evidence(dataset, checkpoint, selection):
    model = _baseline(dataset)[0].load(checkpoint)
    answers, predictions = [], []
    digest = hashlib.sha256()
    with Path(selection["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            outputs = _model_payload(dataset, model, row["inputs"])["outputs"]
            predictions.append(outputs["value"])
            answers.append(row["answer"])
            digest.update((_encode({"id": row["id"], "outputs": outputs}) + "\n").encode())
    if not answers or len(answers) != selection["rows"]:
        raise ValueError("public validation row count mismatch")
    entities = selection.get("entity_count")
    return {"checkpoint_sha256": sha256(checkpoint), "prediction_sha256": digest.hexdigest(),
            "selection_sha256": selection["sha256"], "rows": selection["rows"], "task_id": dataset,
            "status": "ok", "label_status": "available", "units": REGRESSION_UNITS[dataset],
            "entity_count": entities, "support": {"rows": len(answers), "entities": entities},
            "metrics": regression_metrics(dataset, predictions, answers)}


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
            "budget": {"wall_seconds": wall_seconds, "cpu_seconds": wall_seconds,
                       "memory_bytes": 2 * 1024**3, "disk_bytes": 128 * 1024**2}}
    return execute_under_host_limits(spec, str(root / "industrial"))


def _finish_diagnostic(rnd, settings, status, reason, **kwargs):
    settings["diagnostic"]["status"] = status
    return _finish(rnd, rnd.parent.artifact_id, reason, configuration=settings, **kwargs)


def _measure_diagnostic(rnd, candidate, trained, parent_evidence, candidate_evidence,
                        configuration, hypothesis, timestamp):
    diagnostic = configuration["diagnostic"]
    diagnostic.update(parent_checkpoint_sha256=parent_evidence["checkpoint_sha256"],
                      candidate_checkpoint_sha256=candidate_evidence["checkpoint_sha256"],
                      parent_steps=trained["initial_steps"], candidate_steps=trained["final_steps"],
                      parent_public_metrics=parent_evidence["metrics"], candidate_public_metrics=candidate_evidence["metrics"])
    if _remaining_wall(rnd, timestamp) < DIAGNOSTIC_UPLOAD_RESERVE:
        return _finish_diagnostic(rnd, configuration, "budget_unavailable",
                                  "已完成本地配对测量，剩余时间不足以提交候选，保留父检查点。",
                                  hypothesis=hypothesis, change="完成诊断续训和本地配对测量。")

    change = "从父检查点真实续训并提交仅供测量的候选。"
    diagnostic["status"] = "locally_measured"
    submitted = rnd.submit_candidate(candidate.parent, hypothesis=hypothesis, change_summary=change,
                                     configuration=configuration, seed=SEED,
                                     checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV)
    summary = submitted.get("summary")
    metrics = summary.get("metrics") if isinstance(summary, dict) else None
    metric_names = candidate_evidence["metrics"]
    diagnostic["candidate_artifact_id"] = submitted["artifact_id"]
    diagnostic["platform_candidate_metrics"] = {
        name: value for name, value in metrics.items()
        if name in metric_names and primary_metric_valid(rnd.dataset_key, value)
    } if isinstance(metrics, dict) else {}
    metric_available = "rmse" in diagnostic["platform_candidate_metrics"]
    status, reason = (
        ("measured", "诊断候选已收到平台公开 RMSE。实体保护覆盖不足，本轮保留父检查点。")
        if metric_available else
        ("host_metric_unavailable", "诊断候选已提交，平台回执缺少有效 RMSE，本轮保留父检查点。")
    )
    return _finish_diagnostic(rnd, configuration, status, reason, hypothesis=hypothesis, change=change)


def _consider_candidate(rnd, root, timestamp, parent, identity, training, selection, action, *, diagnostic=None):
    current = rnd.parent.artifact_id
    configuration = {key: action[key] for key in ("extra_epochs", "learning_rate_multiplier", "batch_size")}
    train_limits = {}
    if diagnostic is not None:
        configuration["diagnostic"] = diagnostic
        train_limits["wall_cap"] = DIAGNOSTIC_WALL_CAP
    trained = _train_candidate(rnd, parent, identity, training, selection, action, timestamp, root, **train_limits)
    if trained is None or trained["status"] != "completed":
        print("industrial outcome:", None if trained is None else trained["error"], file=sys.stderr)
        if diagnostic is not None:
            if trained is None or trained["status"] == "budget_exceeded":
                return _finish_diagnostic(rnd, configuration, "budget_unavailable",
                                          "诊断续训预算不足，保留父检查点。", hypothesis=action["hypothesis"])
            return _finish_diagnostic(rnd, configuration, "training_failed",
                                      "诊断续训或检查点校验失败，保留父检查点。", hypothesis=action["hypothesis"])
        return _finish(rnd, current, "训练时间不足，或训练与检查点校验未通过。",
                       hypothesis=action["hypothesis"], configuration=configuration)

    candidate = Path(trained["checkpoint_path"])
    try:
        parent_evidence = _public_evidence(rnd.dataset_key, parent, selection)
        candidate_evidence = _public_evidence(rnd.dataset_key, candidate, selection)
    except (OSError, ValueError, OverflowError) as error:
        print("public validation failed:", type(error).__name__, file=sys.stderr)
        if diagnostic is not None:
            return _finish_diagnostic(rnd, configuration, "public_measurement_failed",
                                      "诊断续训已完成，公开配对指标无法核验，保留父检查点。",
                                      hypothesis=action["hypothesis"], change="完成诊断续训。")
        return _finish(rnd, current, "公开验证证据无法核验，保留父模型。",
                       hypothesis=action["hypothesis"], configuration=configuration)
    if diagnostic is not None:
        return _measure_diagnostic(rnd, candidate, trained, parent_evidence, candidate_evidence,
                                   configuration, action["hypothesis"], timestamp)
    decision = gate(rnd.dataset_key, parent_evidence, candidate_evidence, {
        "artifact_valid": True, "data_legal": True, "selection_legal": True, "budget_ok": True,
    }, POLICY)
    if decision["decision"] != "adopt_candidate":
        return _finish(rnd, current, "公开验证保护门要求保留父模型。" + decision["primary_reason"],
                       hypothesis=action["hypothesis"], configuration=configuration)

    change = "从已核验父检查点继续相同 CPU 模型训练，保持 Adam 状态、归一化和随机种子。"
    submitted = rnd.submit_candidate(candidate.parent, hypothesis=action["hypothesis"],
                                     change_summary=change, configuration=configuration, seed=SEED,
                                     checkpoint_paths=["checkpoint.npz"], predict_argv=PREDICT_ARGV)
    summary = submitted.get("summary")
    platform_metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    metric_name = CONTRACTS[rnd.dataset_key][1]
    primary = platform_metrics.get(metric_name) if isinstance(platform_metrics, dict) else None
    if not primary_metric_valid(rnd.dataset_key, primary):
        return _finish(rnd, current, "候选已提交测量，回执未提供可用于比较的主指标。",
                       hypothesis=action["hypothesis"], configuration=configuration)

    reply = _model(rnd, 'Choose "keep" or "candidate". Return exactly {"selection":"keep"} or '
                        '{"selection":"candidate"}. Adopt only if public validation supports it.',
                   {"gate": decision["primary_reason"], "parent_public_metrics": parent_evidence["metrics"],
                    "candidate_public_metrics": candidate_evidence["metrics"],
                    "platform_candidate_metric": {metric_name: primary}})
    try:
        choice = json.loads(reply.text)
    except ValueError:
        choice = None
    adopt = choice == {"selection": "candidate"} and primary_gain_met(
        rnd.dataset_key, parent_evidence["metrics"][metric_name], primary)
    if not adopt:
        return _finish(rnd, current, "最终模型回执或平台公开主指标未满足候选采用条件。",
                       hypothesis=action["hypothesis"], configuration=configuration)
    return _finish(rnd, submitted["artifact_id"], "平台公开主指标和本地保护门均满足阈值，模型回复选择候选。",
                   hypothesis=action["hypothesis"], change=change, configuration=configuration)


def _diagnostic_round(rnd, root, timestamp, parent, identity, training, selection, context):
    settings = {"diagnostic": {"training_rows": training["rows"], "validation_rows": selection["rows"],
                              "validation_entity_count": selection["known_entities"],
                              "validation_missing_entity_rows": selection["missing_entity_rows"],
                              "validation_sha256": selection["sha256"]}}
    if rnd.round_index != 1:
        skip = ("outside_probe_round", "诊断续训限首轮，实体保护覆盖不足，本轮保留父检查点。")
    elif not training["rows"]:
        skip = ("empty_training", "公开训练集为空，保留父检查点。")
    elif selection["rows"] < POLICY["minimum_rows"]:
        skip = ("insufficient_validation", "公开验证不足 30 行，保留父检查点。")
    elif _remaining_wall(rnd, timestamp) < 35:
        skip = ("budget_unavailable", "诊断续训预算不足，保留父检查点。")
    else:
        skip = None

    context["diagnostic_trial_available"] = skip is None
    if skip is not None:
        _model(rnd, SYSTEM + " Only keep is authorized for this round.", dict(context, diagnostic_stop=skip[0]))
        return _finish_diagnostic(rnd, settings, *skip)

    context["diagnostic_training_action"] = DIAGNOSTIC_ACTION
    reply = _model(rnd, SYSTEM + " This round permits one diagnostic-only continuation. Choose keep, "
                   "or choose train with exactly the supplied diagnostic_training_action. A train action "
                   "means you propose measuring that candidate and choosing the current parent afterward "
                   "because entity protection coverage is unavailable. The diagnostic cannot activate a candidate.", context)
    try:
        action = validate_action(reply.text, rnd.dataset_key)
    except ValueError:
        return _finish_diagnostic(rnd, settings, "invalid_model_action", "训练师动作无效，保留父检查点。")
    if action["kind"] == "keep":
        return _finish_diagnostic(rnd, settings, "model_kept", "训练师选择保留父检查点。" + action["stop_reason"])
    if any(action[key] != value for key, value in DIAGNOSTIC_ACTION.items()):
        return _finish_diagnostic(rnd, settings, "invalid_model_action", "训练师动作超出固定诊断参数，保留父检查点。")
    return _consider_candidate(rnd, root, timestamp, parent, identity, training, selection, action,
                               diagnostic=settings["diagnostic"])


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
        # Only the host's explicit public metadata can establish regression coverage.
        if task == "classification":
            coverage = all(selection_support.get(label, 0) >= POLICY["minimum_class_support"] for label in CLASSES)
        else:
            coverage = (selection["rows"] >= POLICY["minimum_rows"] and selection["entity_count"] is not None
                        and selection["entity_count"] >= POLICY["minimum_devices"])
        context = {"task_id": rnd.dataset_key, "task": task, "primary_metric": metric, "round": rnd.round_index,
                   "parent_epochs": identity["epochs"], "parent_steps": identity["steps"],
                   "released_train_rows": training["rows"], "public_validation_rows": selection["rows"],
                   "training_class_support": train_support, "validation_class_support": selection_support,
                   "validation_entity_count": selection["entity_count"],
                   "protection_coverage_available": coverage,
                   "history_count": len(history), "recent_history_ids": [item["id"] for item in history[-5:]]}
        if task == "regression" and not coverage:
            return _diagnostic_round(rnd, root, timestamp, parent, identity, training, selection, context)
        reply = _model(rnd, SYSTEM + " Keep when training rows are empty or protection coverage is unavailable.", context)
        try:
            action = validate_action(reply.text, rnd.dataset_key)
        except ValueError:
            return _finish(rnd, rnd.parent.artifact_id, "模型回复未通过受限动作校验，保留父模型。")
        if action["kind"] == "keep":
            return _finish(rnd, rnd.parent.artifact_id, "模型回复选择保留父模型。" + action["stop_reason"])
        if not training["rows"] or not coverage:
            return _finish(rnd, rnd.parent.artifact_id, "公开投影缺少原保护门所需的类别支持或实体覆盖证据。",
                           hypothesis=action["hypothesis"])
        return _consider_candidate(rnd, root, timestamp, parent, identity, training, selection, action)


@lru_cache(maxsize=1)
def _prediction_model(checkpoint, expected_dataset):
    if expected_dataset is None:
        with np.load(checkpoint, allow_pickle=False) as data:
            expected_dataset = json.loads(str(data["metadata"]))["profile"]
    if expected_dataset not in PACKS:
        raise ValueError("checkpoint profile is unsupported")
    inspect(checkpoint, expected_dataset)
    return expected_dataset, _baseline(expected_dataset)[0].load(checkpoint)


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
