"""Independent metrics and frozen deterministic candidate gate."""
import hashlib
import json
import math
from decimal import Decimal
from .summary import summarize

CLASSES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
POLICY = {"schema_version": 1, "a_class_drop_max": 0.02,
          "a_macro_f1_gain_min": 0.002, "bc_relative_rmse_gain_min": 0.005,
          "b_relative_mae_rise_max": 0.01, "c_positive_error_p95_absolute_rise_max": 1.0,
          "c_positive_error_p95_relative_rise_max": 0.01, "minimum_class_support": 5,
          "minimum_devices": 2, "minimum_rows": 30, "positive_scale_floor": 1e-12}


# Capture the canonical policy once; mutations to the exposed convenience dict cannot
# change the accepted policy or its reported hash.
_POLICY_JSON = json.dumps(POLICY, sort_keys=True, separators=(",", ":"), allow_nan=False)
_POLICY_HASH = hashlib.sha256(_POLICY_JSON.encode("utf-8")).hexdigest()


def _number(x):
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _hash(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _valid_policy(config):
    try:
        return isinstance(config, dict) and json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False) == _POLICY_JSON
    except (ValueError, TypeError):
        return False


def primary_metric_valid(task_id, value):
    if not _number(value) or value < 0:
        return False
    if task_id == "A":
        return value <= 1
    return task_id in ("B", "C")


def primary_gain_met(task_id, parent, candidate):
    """Use the same frozen primary threshold for local and host measurements."""
    if not primary_metric_valid(task_id, parent) or not primary_metric_valid(task_id, candidate):
        return False
    before, after = Decimal(str(parent)), Decimal(str(candidate))
    if task_id == "A":
        return after - before >= Decimal("0.002")
    return (before - after) / max(before, Decimal("1e-12")) >= Decimal("0.005")


def regression_metrics(task_id, predictions, answers):
    """Calculate the frozen public-validation metrics for a regression task."""
    import numpy as np

    errors = np.asarray(predictions, dtype=np.float64) - np.asarray(answers, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        metrics = {"rmse": float(np.sqrt(np.mean(errors ** 2))), "mae": float(np.mean(np.abs(errors)))}
        if task_id == "C":
            metrics.update(overestimate_rate=float(np.mean(errors > 0)),
                           positive_error_p95=float(np.quantile(np.maximum(errors, 0), .95, method="linear")))
    if not all(_number(value) for value in metrics.values()):
        raise ValueError("nonfinite computed metric")
    return metrics


def gate(task_id, parent, candidate, context, config):
    """Fail closed on a changed policy or unbound/incomplete metric bundles."""
    policy_hash = _POLICY_HASH
    result = {"schema_version": 1, "decision": "keep_current", "primary_reason": "invalid_artifact",
              "gate_config_sha256": policy_hash,
              "parent_checkpoint_sha256": parent.get("checkpoint_sha256") if isinstance(parent, dict) else None,
              "candidate_checkpoint_sha256": candidate.get("checkpoint_sha256") if isinstance(candidate, dict) else None}
    if task_id not in ("A", "B", "C") or not all(isinstance(x, dict) for x in (parent, candidate, context)) or not _valid_policy(config):
        return result
    if (context.get("artifact_valid") is not True or parent.get("task_id") != task_id or candidate.get("task_id") != task_id or
        parent.get("status") != "ok" or candidate.get("status") != "ok" or not _hash(parent.get("checkpoint_sha256")) or
        not _hash(candidate.get("checkpoint_sha256")) or not _hash(parent.get("prediction_sha256")) or
        not _hash(candidate.get("prediction_sha256")) or not _hash(parent.get("selection_sha256")) or
        parent.get("units") != {"A": "class", "B": "minutes", "C": "cycles"}[task_id] or
        candidate.get("units") != parent.get("units") or
        parent.get("selection_sha256") != candidate.get("selection_sha256") or parent.get("rows") != candidate.get("rows") or
        parent.get("entity_count") != candidate.get("entity_count") or parent.get("label_status") != "available" or
        candidate.get("label_status") != "available" or not isinstance(parent.get("metrics"), dict) or
        not isinstance(candidate.get("metrics"), dict)):
        return result
    if context.get("data_legal") is not True or context.get("selection_legal") is not True:
        result["primary_reason"] = "illegal_data"
        return result
    if context.get("budget_ok") is not True:
        result["primary_reason"] = "budget_exceeded"
        return result
    pm, cm = parent["metrics"], candidate["metrics"]
    enough = context.get("insufficiency") in (None, False) and type(parent.get("rows")) is int and parent["rows"] > 0
    if task_id == "A":
        ps, cs = parent.get("support"), candidate.get("support")
        enough = enough and isinstance(ps, dict) and ps == cs and all(type(ps.get(k)) is int and ps[k] >= 5 for k in CLASSES) and sum(ps[k] for k in CLASSES) == parent["rows"]
        enough = (enough and _number(pm.get("macro_f1")) and _number(cm.get("macro_f1")) and
                  isinstance(pm.get("class_f1"), dict) and isinstance(cm.get("class_f1"), dict) and
                  all(_number(pm["class_f1"].get(k)) and _number(cm["class_f1"].get(k)) and 0 <= pm["class_f1"][k] <= 1 and 0 <= cm["class_f1"][k] <= 1 for k in CLASSES) and 0 <= pm["macro_f1"] <= 1 and 0 <= cm["macro_f1"] <= 1)
    else:
        enough = (enough and parent["rows"] >= 30 and type(parent.get("entity_count")) is int and parent["entity_count"] >= 2 and
                  _number(pm.get("rmse")) and _number(cm.get("rmse")) and pm["rmse"] >= 0 and cm["rmse"] >= 0)
        field = "mae" if task_id == "B" else "positive_error_p95"
        enough = enough and _number(pm.get(field)) and _number(cm.get(field)) and pm[field] >= 0 and cm[field] >= 0
    if not enough:
        result["primary_reason"] = "insufficient_evidence"
        return result
    if task_id == "A":
        sufficient_gain = primary_gain_met(task_id, pm["macro_f1"], cm["macro_f1"])
        protection = all(Decimal(str(pm["class_f1"][k])) - Decimal(str(cm["class_f1"][k])) <= Decimal("0.02") for k in CLASSES)
    else:
        sufficient_gain = primary_gain_met(task_id, pm["rmse"], cm["rmse"])
        if task_id == "B":
            protection = (Decimal(str(cm["mae"])) - Decimal(str(pm["mae"]))) / max(Decimal(str(pm["mae"])), Decimal("1e-12")) <= Decimal("0.01")
        else:
            protection = Decimal(str(cm["positive_error_p95"])) - Decimal(str(pm["positive_error_p95"])) <= max(Decimal("1"), Decimal("0.01") * Decimal(str(pm["positive_error_p95"])))
    if not sufficient_gain:
        result["primary_reason"] = "primary_gain_too_small"
    elif not protection:
        result["primary_reason"] = "protection_failed"
    else:
        result.update(decision="adopt_candidate", primary_reason="adopt")
    return result


def evaluate(task_id, dataset_manifest, prediction_manifest):
    """Validate complete ordered prediction evidence and calculate metrics independently."""
    from pathlib import Path
    result = {"schema_version": 1, "task_id": task_id, "selection_sha256": None, "prediction_sha256": None,
              "checkpoint_sha256": None, "rows": 0, "entity_count": 0,
              "label_status": "unavailable", "units": None,
              "metrics": None, "support": None, "status": "invalid_artifact", "reason": None}
    try:
        if task_id not in ("A", "B", "C") or not isinstance(dataset_manifest, dict) or not isinstance(prediction_manifest, dict):
            raise ValueError("invalid manifest or task")
        result["units"] = {"A": "class", "B": "minutes", "C": "cycles"}[task_id]
        if dataset_manifest.get("task_id") != task_id or dataset_manifest.get("label_status") != "available":
            raise ValueError("dataset task or label status mismatch")
        if prediction_manifest.get("status") != "completed":
            raise ValueError("prediction not completed")
        dpath, ppath = Path(dataset_manifest["path"]), Path(prediction_manifest["path"])
        dbytes, pbytes = dpath.read_bytes(), ppath.read_bytes()
        dsha, psha = hashlib.sha256(dbytes).hexdigest(), hashlib.sha256(pbytes).hexdigest()
        if (dsha != dataset_manifest.get("sha256") or psha != prediction_manifest.get("sha256") or
            prediction_manifest.get("dataset_sha256") != dsha or not _hash(prediction_manifest.get("checkpoint_sha256"))):
            raise ValueError("digest binding mismatch")
        result.update(selection_sha256=dsha, prediction_sha256=psha,
                      checkpoint_sha256=prediction_manifest["checkpoint_sha256"])
        data = [json.loads(line) for line in dbytes.decode("utf-8").splitlines()]
        pred = [json.loads(line) for line in pbytes.decode("utf-8").splitlines()]
        if type(dataset_manifest.get("rows")) is not int or type(prediction_manifest.get("rows")) is not int or len(data) == 0 or len(data) != len(pred) or len(data) != dataset_manifest.get("rows") or len(data) != prediction_manifest.get("rows"):
            raise ValueError("row count mismatch")
        ids, entities, truth, values = set(), set(), [], []
        for i, (row, output) in enumerate(zip(data, pred)):
            if not isinstance(row, dict) or not isinstance(output, dict) or set(output) != {"request_seq", "sample_id", "payload"}:
                raise ValueError("invalid row envelope")
            payload = output["payload"]
            if not isinstance(payload, dict) or set(payload) != {"outputs"}:
                raise ValueError("invalid payload")
            sid = row["id"]
            if not isinstance(sid, str) or not sid or sid in ids or type(output.get("request_seq")) is not int or output.get("request_seq") != i or output.get("sample_id") != sid:
                raise ValueError("duplicate ID or prediction sequence mismatch")
            ids.add(sid)
            meta = row["meta"]
            if task_id == "A":
                if meta["source_batch"] is None or str(meta["source_batch"]) == "":
                    raise ValueError("missing entity")
                entities.add(str(meta["source_batch"]))
                if row["answer"] not in CLASSES:
                    raise ValueError("unknown class")
                scores = output["payload"]["outputs"]
                if not isinstance(scores, list) or len(scores) != len(CLASSES) or any(not isinstance(x, dict) or set(x) != {"label", "score"} or x.get("label") != label or not _number(x.get("score")) or not 0 <= x["score"] <= 1 for x, label in zip(scores, CLASSES)) or not math.isclose(sum(x["score"] for x in scores), 1.0, rel_tol=0, abs_tol=1e-12):
                    raise ValueError("invalid class score vector")
                values.append(CLASSES[max(range(len(scores)), key=lambda j: scores[j]["score"])])
            else:
                entity = [meta["bearing"]] if task_id == "B" else [meta["source_subset"], meta["unit"]]
                if any(value is None or str(value) == "" for value in entity):
                    raise ValueError("missing entity")
                entities.add(json.dumps(entity, separators=(",", ":")))
                regression = payload["outputs"]
                if not isinstance(regression, dict) or set(regression) != {"value"}:
                    raise ValueError("invalid regression payload")
                value = regression["value"]
                if not _number(row["answer"]) or row["answer"] < 0 or not _number(value) or value < 0:
                    raise ValueError("nonfinite regression value")
                values.append(float(value))
            truth.append(row["answer"])
        if task_id == "A":
            confusion = [[0 for _ in CLASSES] for _ in CLASSES]
            for expected, actual in zip(truth, values):
                confusion[CLASSES.index(expected)][CLASSES.index(actual)] += 1
            support = {label: sum(confusion[i]) for i, label in enumerate(CLASSES)}
            f1 = {}
            for i, label in enumerate(CLASSES):
                tp = confusion[i][i]
                denominator = sum(confusion[i]) + sum(row[i] for row in confusion)
                f1[label] = 2 * tp / denominator if denominator else 0.0
            metrics = {"macro_f1": sum(f1.values()) / len(CLASSES), "accuracy": sum(confusion[i][i] for i in range(len(CLASSES))) / len(truth),
                       "class_f1": f1, "confusion": confusion}
        else:
            metrics = regression_metrics(task_id, values, truth)
            support = {"rows": len(data), "entities": len(entities)}
        result.update(rows=len(data), entity_count=len(entities), label_status="available", metrics=metrics,
                      support=support, status="ok")
    except (ValueError, TypeError, KeyError, OSError, OverflowError, UnicodeError, json.JSONDecodeError) as exc:
        result["reason"] = str(exc)
    return result

