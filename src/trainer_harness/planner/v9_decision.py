"""Validate recipe choices against host-supplied experiment and evidence bindings."""

import json
import re


FIELDS = ("extra_epochs", "learning_rate_multiplier", "batch_size")
SYSTEM = (
    'Choose a listed recipe_id or "keep" using the released evidence. Return only JSON with '
    'recipe_id, evidence_refs (a list of supplied IDs), hypothesis and expected_evidence. '
    'A train choice must cite current_release and the previous candidate when provided. '
    'Keep hypothesis and expected_evidence to one short sentence each. '
    'For keep, explain the reason in hypothesis. Do not invent parameters or evidence.'
)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate model reply field")
        result[key] = value
    return result


def parse_model_json(text):
    """Read bare JSON or a single Markdown JSON block."""
    if not isinstance(text, str):
        raise ValueError("invalid model reply")
    content = text.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", content,
                          flags=re.IGNORECASE | re.DOTALL)
    try:
        return json.loads(fenced[1] if fenced else content, object_pairs_hook=_unique_pairs)
    except RecursionError as exc:
        raise ValueError("invalid model reply") from exc


def parse_choice(text, recipes, evidence_refs):
    reply = parse_model_json(text)
    if not isinstance(reply, dict) or set(reply) != {
        "recipe_id", "evidence_refs", "hypothesis", "expected_evidence"
    }:
        raise ValueError("invalid recipe reply fields")
    recipe_id = reply["recipe_id"]
    refs = reply["evidence_refs"]
    hypothesis = reply["hypothesis"]
    expected = reply["expected_evidence"]
    if (not isinstance(recipe_id, str) or not isinstance(refs, list)
            or any(not isinstance(ref, str) for ref in refs)
            or len(set(refs)) != len(refs) or not set(refs).issubset(evidence_refs)
            or any(not isinstance(value, str) or not value.strip() or len(value) > 400
                   for value in (hypothesis, expected))):
        raise ValueError("invalid recipe or evidence reference")
    if recipe_id == "keep":
        return {"kind": "keep", "stop_reason": hypothesis.strip()}
    if recipe_id not in recipes or set(refs) != set(evidence_refs):
        raise ValueError("unavailable recipe or missing experiment evidence")
    return {"kind": "train", **recipes[recipe_id], "recipe_id": recipe_id,
            "evidence_refs": refs, "hypothesis": hypothesis.strip(),
            "expected_evidence": expected.strip()}


def recipe_id(values, policy):
    epochs, multiplier, batch = values
    return f"{policy}-e{epochs}-lr{multiplier:g}-b{batch}"


def compact_experiment(previous):
    """Keep the last measured result and relative evidence, excluding historic prose."""
    if previous is None:
        return None
    parent = previous.get("parent_metrics", {})
    candidate = previous.get("candidate_metrics", {})
    changes = {
        key: round(candidate[key] - parent[key], 8)
        for key in ("macro_f1", "rmse", "mae", "positive_error_p95", "nasa_mean")
        if type(candidate.get(key)) in (float, int) and type(parent.get(key)) in (float, int)
    }
    class_scores = parent.get("class_f1", {})
    candidate_scores = candidate.get("class_f1", {})
    if class_scores and candidate_scores:
        changes["class_f1"] = {
            label: round(candidate_scores[label] - value, 6)
            for label, value in class_scores.items() if label in candidate_scores
        }
    return {"candidate_id": previous["candidate_id"], "round": previous["round"],
            "selected": previous.get("selected_artifact_id") == previous["candidate_id"],
            "metric_changes": changes, "gate_reason": previous.get("gate_reason"),
            "recipe_id": previous.get("recipe_id"), "cost": previous.get("cost")}


def should_pause(attempts, parent_sha, training):
    if len(attempts) < 3:
        return False
    first, last = attempts[-2:]
    if any(item.get("parent_sha256") != parent_sha or item.get("gate_passed") is not False
           for item in (first, last)):
        return False
    old_entities = last.get("released_entity_signatures")
    new_entities = training.get("released_entity_signatures")
    if old_entities is not None and new_entities is not None and set(new_entities) - set(old_entities):
        return False
    old_rows, new_rows = last.get("training_rows"), training["rows"]
    old_sha, new_sha = last.get("train_sha256"), training["sha256"]
    return not (type(old_rows) is int and old_rows > 0 and old_sha != new_sha
                and new_rows * 10 >= old_rows * 11)

