"""Protect regression adoption when official validation has rows but no entity groups."""

from decimal import Decimal
import hashlib
import json

from .api import POLICY, gate, primary_gain_met, primary_metric_valid


PUBLIC_REGRESSION_MIN_ROWS = 64

_ROW_POLICY = {
    "schema_version": 1,
    "mode": "public_rows",
    "panel_split": "odd_even_validation_order",
    "minimum_rows": PUBLIC_REGRESSION_MIN_ROWS,
    "panel_count": 2,
    "minimum_panel_rows": PUBLIC_REGRESSION_MIN_ROWS // 2,
    "maximum_panel_row_difference": 1,
    "minimum_relative_rmse_gain": POLICY["bc_relative_rmse_gain_min"],
    "maximum_panel_rmse_rise": 0,
    "b_relative_mae_rise_max": POLICY["b_relative_mae_rise_max"],
    "c_positive_error_p95_absolute_rise_max": POLICY["c_positive_error_p95_absolute_rise_max"],
    "c_positive_error_p95_relative_rise_max": POLICY["c_positive_error_p95_relative_rise_max"],
    "positive_scale_floor": POLICY["positive_scale_floor"],
}
_ROW_POLICY_SHA256 = hashlib.sha256(json.dumps(
    _ROW_POLICY, sort_keys=True, separators=(",", ":"), allow_nan=False,
).encode("utf-8")).hexdigest()
_SECONDARY = {"B": "mae", "C": "positive_error_p95"}


def _panel_rows(evidence):
    rows = evidence.get("rows")
    panels = evidence.get("panels")
    if type(rows) is not int or rows < _ROW_POLICY["minimum_rows"] or not isinstance(panels, list):
        return None
    if len(panels) != _ROW_POLICY["panel_count"]:
        return None
    counts = []
    for panel in panels:
        if not isinstance(panel, dict):
            return None
        count = panel.get("rows")
        if type(count) is not int or count < _ROW_POLICY["minimum_panel_rows"]:
            return None
        counts.append(count)
    if sum(counts) != rows or max(counts) - min(counts) > _ROW_POLICY["maximum_panel_row_difference"]:
        return None
    return counts


def _valid_pair(task_id, before, after):
    return all(isinstance(metrics, dict) and all(primary_metric_valid(task_id, metrics.get(name))
               for name in ("rmse", _SECONDARY[task_id])) for metrics in (before, after))


def _secondary_protected(task_id, before, after):
    field = _SECONDARY[task_id]
    parent = Decimal(str(before[field]))
    rise = Decimal(str(after[field])) - parent
    if task_id == "B":
        return rise / max(parent, Decimal(str(_ROW_POLICY["positive_scale_floor"]))) <= Decimal(
            str(_ROW_POLICY["b_relative_mae_rise_max"]))
    return rise <= max(Decimal(str(_ROW_POLICY["c_positive_error_p95_absolute_rise_max"])),
                       parent * Decimal(str(_ROW_POLICY["c_positive_error_p95_relative_rise_max"])))


def public_regression_gate(task_id, parent, candidate, context):
    """Use the public-row policy only when neither evidence bundle has entity counts."""
    result = gate(task_id, parent, candidate, context, POLICY)
    if task_id not in ("B", "C") or result["primary_reason"] != "insufficient_evidence":
        return result
    if any("entity_count" not in evidence or evidence["entity_count"] is not None
           for evidence in (parent, candidate)):
        return result
    insufficiency = context.get("insufficiency")
    if insufficiency is not None and insufficiency is not False:
        return result

    result.update(mode=_ROW_POLICY["mode"], gate_config_sha256=_ROW_POLICY_SHA256)
    rows = parent.get("rows")
    if type(rows) is int and rows < PUBLIC_REGRESSION_MIN_ROWS:
        result["primary_reason"] = "insufficient_public_rows"
        return result
    parent_counts = _panel_rows(parent)
    if parent_counts is None or parent_counts != _panel_rows(candidate):
        result["primary_reason"] = "invalid_public_panels"
        return result

    before, after = parent["metrics"], candidate["metrics"]
    panel_pairs = [(left.get("metrics"), right.get("metrics"))
                   for left, right in zip(parent["panels"], candidate["panels"])]
    if not all(_valid_pair(task_id, left, right) for left, right in [(before, after), *panel_pairs]):
        result["primary_reason"] = "invalid_public_metrics"
    elif not primary_gain_met(task_id, before["rmse"], after["rmse"]):
        result["primary_reason"] = "primary_gain_too_small"
    elif any(right["rmse"] > left["rmse"] for left, right in panel_pairs):
        result["primary_reason"] = "panel_primary_regressed"
    elif not _secondary_protected(task_id, before, after):
        result["primary_reason"] = "protection_failed"
    elif any(not _secondary_protected(task_id, left, right) for left, right in panel_pairs):
        result["primary_reason"] = "panel_protection_failed"
    else:
        result.update(decision="adopt_candidate", primary_reason="adopt")
    return result
