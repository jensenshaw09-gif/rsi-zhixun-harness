"""Same-window asymmetric and low-remaining-life protection for C."""

import math

import numpy as np


LOW_RUL_LIMIT = 105
MINIMUM_LOW_RUL_ROWS = 30


def tail_metrics(predictions, answers):
    actual = np.asarray(answers, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if (actual.ndim != 1 or actual.shape != predicted.shape or not len(actual)
            or not np.isfinite(actual).all() or not np.isfinite(predicted).all()):
        raise ValueError("C tail metrics require finite paired predictions and answers")

    try:
        with np.errstate(over="raise", invalid="raise"):
            error = predicted - actual
            penalty = np.expm1(np.abs(error) / np.where(error < 0, 13.0, 10.0))
            # Divide before summing so an otherwise representable mean can be reported.
            nasa_mean = float((penalty / len(penalty)).sum())
    except FloatingPointError as exc:
        raise ValueError("C NASA penalty is nonfinite") from exc
    low_rul = error[actual < LOW_RUL_LIMIT]
    low_rul_p95 = (
        float(np.quantile(np.maximum(low_rul, 0), .95, method="linear"))
        if len(low_rul) >= MINIMUM_LOW_RUL_ROWS else None
    )
    return {
        "nasa_mean": nasa_mean,
        "low_rul_rows": len(low_rul),
        "low_rul_positive_error_p95": low_rul_p95,
    }


def _nonnegative_finite(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def protect_c_tail(decision, parent, candidate):
    """Apply only after the existing primary and regression guards pass."""
    if decision["decision"] != "adopt_candidate":
        return decision
    before = parent.get("metrics", {})
    after = candidate.get("metrics", {})
    count = before.get("low_rul_rows")
    nasa_before, nasa_after = before.get("nasa_mean"), after.get("nasa_mean")
    low_before = before.get("low_rul_positive_error_p95")
    low_after = after.get("low_rul_positive_error_p95")
    if (not parent.get("selection_sha256")
            or parent["selection_sha256"] != candidate.get("selection_sha256")
            or type(parent.get("rows")) is not int or parent["rows"] != candidate.get("rows")
            or type(count) is not int or not 0 <= count <= parent["rows"]
            or type(after.get("low_rul_rows")) is not int or count != after["low_rul_rows"]
            or not _nonnegative_finite(nasa_before) or not _nonnegative_finite(nasa_after)
            or (count >= MINIMUM_LOW_RUL_ROWS and
                (not _nonnegative_finite(low_before) or not _nonnegative_finite(low_after)))):
        return dict(decision, decision="keep_current", primary_reason="c_tail_evidence_invalid")
    if nasa_after > nasa_before:
        return dict(decision, decision="keep_current", primary_reason="c_nasa_mean_worsened")
    if count >= MINIMUM_LOW_RUL_ROWS and low_after > low_before:
        return dict(decision, decision="keep_current", primary_reason="c_low_rul_tail_worsened")
    return decision
