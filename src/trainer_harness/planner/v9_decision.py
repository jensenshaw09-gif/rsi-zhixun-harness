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
CANDIDATE_SYSTEM = (
    'V13 training selector. Candidates are freshly retrained on current_release. '
    'If measurement_quota.quota_probe_required is true and allowed_candidate_ids is non-empty, '
    'pick one from allowed_candidate_ids (e.g. preferred_candidate_id) for mandatory host measurement; '
    'host gates preserve the parent if unsafe. Otherwise pick an eligible id from allowed_candidate_ids, '
    'or "keep" if empty/unsafe. Return ONLY JSON: '
    '{"candidate_id":str,"evidence_refs":[str],"hypothesis":str,"expected_evidence":str}.'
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
            "recipe_id": previous.get("recipe_id"), "family": previous.get("family"),
            "cost": previous.get("cost")}


def _extract_json_object(text):
    """Parse bare/fenced JSON or extract the first JSON object as a resilient helper."""
    try:
        return parse_model_json(text)
    except ValueError:
        if not isinstance(text, str):
            raise
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in model reply")
        return json.loads(text[start : end + 1], object_pairs_hook=_unique_pairs)


def parse_candidate_choice_with_fallback(
    text,
    allowed_ids,
    evidence_refs,
    *,
    fallback_id="keep",
    strict_keep_on_error=False,
):
    """Parse 27B single-RPC candidate selection JSON without silent evidence backfill.

    Preserves the model's raw `evidence_refs` without silently backfilling missing/invalid refs.
    When `strict_keep_on_error=True` (or `fallback_id == "keep"`), any unparseable or invalid
    model reply explicitly resolves to `"keep"` with `fallback_used=True` and `parse_status` recorded.
    """
    allowed_set = set(allowed_ids)
    refs_list = list(evidence_refs)
    effective_fallback = "keep" if (strict_keep_on_error or fallback_id == "keep" or fallback_id not in allowed_set) else fallback_id
    default_hypothesis = (
        f"Deterministic fallback to best locally gated candidate {effective_fallback}."
        if effective_fallback != "keep"
        else "No valid candidate selection parsed from model reply; keep parent."
    )
    default_expected = "Host evaluation confirms net primary gain while preserving protections."

    raw_refs_seen = []
    try:
        reply = _extract_json_object(text)
        if not isinstance(reply, dict):
            raise ValueError("reply must be a JSON object")
        raw_refs_val = reply.get("evidence_refs", [])
        if isinstance(raw_refs_val, list):
            raw_refs_seen = [r for r in raw_refs_val if isinstance(r, str)]
        valid_refs = [r for r in dict.fromkeys(raw_refs_seen) if r in refs_list]
        cid = reply.get("candidate_id")
        if not isinstance(cid, str) or (cid != "keep" and cid not in allowed_set):
            raise ValueError("invalid candidate_id")
        hypothesis = reply.get("hypothesis")
        expected = reply.get("expected_evidence")
        hyp_text = hypothesis.strip()[:400] if isinstance(hypothesis, str) and hypothesis.strip() else default_hypothesis
        exp_text = expected.strip()[:400] if isinstance(expected, str) and expected.strip() else default_expected
        if cid == "keep":
            return {
                "kind": "keep",
                "candidate_id": "keep",
                "raw_candidate_id": "keep",
                "evidence_refs": valid_refs,
                "raw_evidence_refs": raw_refs_seen,
                "evidence_refs_valid": True,
                "hypothesis": hyp_text,
                "expected_evidence": exp_text,
                "fallback_used": False,
                "parse_status": "parsed_valid",
                "parse_error": None,
            }
        return {
            "kind": "select",
            "candidate_id": cid,
            "raw_candidate_id": cid,
            "evidence_refs": valid_refs,
            "raw_evidence_refs": raw_refs_seen,
            "evidence_refs_valid": bool(valid_refs) if refs_list else True,
            "hypothesis": hyp_text,
            "expected_evidence": exp_text,
            "fallback_used": False,
            "parse_status": "parsed_valid",
            "parse_error": None,
        }
    except (ValueError, TypeError) as exc:
        if effective_fallback == "keep":
            return {
                "kind": "keep",
                "candidate_id": "keep",
                "raw_candidate_id": None,
                "evidence_refs": [],
                "raw_evidence_refs": raw_refs_seen,
                "evidence_refs_valid": False,
                "hypothesis": default_hypothesis,
                "expected_evidence": default_expected,
                "fallback_used": True,
                "parse_status": "parse_error",
                "parse_error": str(exc),
            }
        return {
            "kind": "select",
            "candidate_id": effective_fallback,
            "raw_candidate_id": None,
            "evidence_refs": [],
            "raw_evidence_refs": raw_refs_seen,
            "evidence_refs_valid": False,
            "hypothesis": default_hypothesis,
            "expected_evidence": default_expected,
            "fallback_used": True,
            "parse_status": "parse_error",
            "parse_error": str(exc),
        }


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

