"""Strict output validation shared by a future prediction publication boundary."""
import json
from itertools import zip_longest
from .predict_worker import validate_payload


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def validate_prediction_lines(task_id, expected_ids, lines):
    """Reject partial, extra, malformed, duplicated, misordered, or invalid output.

    This function does not publish anything. Caller must also check process exit
    status and atomically publish only after the complete input has passed.
    """
    sentinel = object()
    seen = set()
    count = 0
    for seq, (sample_id, line) in enumerate(zip_longest(expected_ids, lines, fillvalue=sentinel)):
        if sample_id is sentinel or line is sentinel:
            raise ValueError("prediction count mismatch")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("invalid or duplicate expected ID")
        seen.add(sample_id)
        row = json.loads(line, object_pairs_hook=_object, parse_constant=_constant)
        if not isinstance(row, dict) or set(row) != {"request_seq", "sample_id", "payload"}:
            raise ValueError("invalid prediction envelope")
        if type(row["request_seq"]) is not int or row["request_seq"] != seq or row["sample_id"] != sample_id:
            raise ValueError("prediction identity/order mismatch")
        validate_payload(task_id, row["payload"])
        count += 1
    if not count:
        raise ValueError("empty prediction batch")
    return count
