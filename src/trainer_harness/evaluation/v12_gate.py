"""V12 local multi-candidate gating and compact validation diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from .api import CLASSES, POLICY, primary_metric_valid, regression_metrics
from .c_tail import LOW_RUL_LIMIT, MINIMUM_LOW_RUL_ROWS, tail_metrics
from .public_regression import PUBLIC_REGRESSION_MIN_ROWS
from ..executor.hybrid_features import build_pseudo_group_keys

V12_GATE_POLICY = {
    "schema_version": 5,
    "mode": "v20_non_inferior_net_gain_entity_guarded",
    "a_class_drop_max": POLICY["a_class_drop_max"],
    "b_relative_mae_rise_max": POLICY["b_relative_mae_rise_max"],
    "c_positive_error_p95_absolute_rise_max": POLICY["c_positive_error_p95_absolute_rise_max"],
    "c_positive_error_p95_relative_rise_max": POLICY["c_positive_error_p95_relative_rise_max"],
    "c_nasa_non_worsening": True,
    "c_low_rul_p95_non_worsening": True,
    "c_low_rul_p95_cond_nasa_slack_max": 0.5,
    "c_low_rul_p95_cond_nasa_drop_min_rel": 0.05,
    "c_pareto_rescue_min_nasa_drop_rel": 0.12,
    "c_pareto_rescue_max_rmse_rise_rel": 0.015,
    "c_pareto_rescue_max_rmse_rise_abs": 0.75,
    "c_pareto_rescue_major_low_p95_slack_enabled": False,
    "c_pareto_rescue_require_hetero_min_non_dom_weight": 0.10,
    "c_pareto_rescue_forbid_residual": True,
    "entity_group_mean_non_worsening": True,
    "entity_rmse_relative_rise_max": 0.25,
    "entity_rmse_absolute_rise_max": 15.0,
    "minimum_rows": POLICY["minimum_rows"],
    "minimum_ungrouped_regression_rows": PUBLIC_REGRESSION_MIN_ROWS,
    "minimum_class_support": POLICY["minimum_class_support"],
    "static_baseline_floor": True,
    "strict_keep_on_parse_error": True,
    "self_blend_exact_reuse": True,
}
V12_GATE_SHA256 = hashlib.sha256(
    json.dumps(V12_GATE_POLICY, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
).hexdigest()


def _finite_nonneg(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0


def net_primary_gain(task_id: str, parent_value: float, candidate_value: float, *, eps: float = 1e-9) -> bool:
    """Return True iff candidate strictly improves primary metric over parent (no cliff)."""
    if not primary_metric_valid(task_id, parent_value) or not primary_metric_valid(task_id, candidate_value):
        return False
    if task_id == "A":
        return float(candidate_value) > float(parent_value) + eps
    return float(candidate_value) < float(parent_value) - eps


def meets_baseline_floor(
    task_id: str,
    candidate_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None,
    *,
    eps: float = 1e-9,
) -> bool:
    """Ensure candidate does not underperform the static baseline floor on primary metric."""
    if baseline_metrics is None:
        return True
    key = "macro_f1" if task_id == "A" else "rmse"
    cand_val = candidate_metrics.get(key)
    base_val = baseline_metrics.get(key)
    if not primary_metric_valid(task_id, cand_val) or not primary_metric_valid(task_id, base_val):
        return False
    if task_id == "A":
        return float(cand_val) >= float(base_val) - eps
    return float(cand_val) <= float(base_val) + eps


def compute_validation_metrics(
    task_id: str,
    preds: np.ndarray,
    y_val: np.ndarray,
    *,
    x_val: np.ndarray | None = None,
    group_keys: list[str] | None = None,
    pseudo_group_keys: list[str] | None = None,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Compute vectorized public validation metrics, panels, and optional diagnostics."""
    y_arr = np.asarray(y_val)
    n = len(y_arr)
    if n == 0 or len(preds) != n:
        raise ValueError("validation predictions and targets must be non-empty and aligned")

    if task_id == "A":
        probs = np.asarray(preds, dtype=np.float64)
        pred_idx = np.argmax(probs, axis=1) if probs.ndim == 2 else np.asarray(preds, dtype=np.int64)
        y_idx = y_arr.astype(np.int64, copy=False)
        confusion = [[0] * 6 for _ in range(6)]
        for actual, predicted in zip(y_idx.tolist(), pred_idx.tolist(), strict=True):
            confusion[actual][predicted] += 1
        support = {label: sum(confusion[i]) for i, label in enumerate(CLASSES)}
        class_f1: dict[str, float] = {}
        for i, label in enumerate(CLASSES):
            tp = confusion[i][i]
            denom = support[label] + sum(confusion[r][i] for r in range(6))
            class_f1[label] = 2.0 * tp / denom if denom else 0.0
        accuracy = sum(confusion[i][i] for i in range(6)) / n
        metrics: dict[str, Any] = {
            "macro_f1": sum(class_f1.values()) / len(CLASSES),
            "accuracy": accuracy,
            "class_f1": class_f1,
        }
        result: dict[str, Any] = {
            "task_id": "A",
            "rows": n,
            "support": support,
            "metrics": metrics,
            "panels": None,
        }
        if include_diagnostics:
            off_diag = []
            for i, act_lbl in enumerate(CLASSES):
                for j, pred_lbl in enumerate(CLASSES):
                    if i != j and confusion[i][j] > 0:
                        off_diag.append({"actual": act_lbl, "predicted": pred_lbl, "count": confusion[i][j]})
            off_diag.sort(key=lambda item: -item["count"])
            result["diagnostics"] = {"top_confusions": off_diag[:4]}
        return result

    preds_1d = np.asarray(preds, dtype=np.float64)
    y_1d = y_arr.astype(np.float64, copy=False)
    if not np.isfinite(preds_1d).all() or (preds_1d < 0).any():
        raise ValueError("invalid regression predictions")
    metrics = regression_metrics(task_id, preds_1d, y_1d)
    if task_id == "C":
        metrics.update(tail_metrics(preds_1d, y_1d))
        err_c = preds_1d - y_1d
        pen_c = np.expm1(np.abs(err_c) / np.where(err_c < 0, 13.0, 10.0))
        metrics["nasa_over_mean"] = float((np.where(err_c > 0.0, pen_c, 0.0) / n).sum())
        metrics["nasa_under_mean"] = float((np.where(err_c < 0.0, pen_c, 0.0) / n).sum())
    panels = None
    if n >= POLICY["minimum_rows"]:
        panels = [
            {"rows": len(y_1d[offset::2]), "metrics": regression_metrics(task_id, preds_1d[offset::2], y_1d[offset::2])}
            for offset in (0, 1)
        ]
    entity_groups = None
    if group_keys is not None and len(group_keys) == n and all(isinstance(g, str) and g for g in group_keys):
        grouped_idx: dict[str, list[int]] = {}
        for idx, gname in enumerate(group_keys):
            grouped_idx.setdefault(gname, []).append(idx)
        if len(grouped_idx) >= POLICY["minimum_devices"]:
            per_group = {
                gname: {
                    "rows": len(idxs),
                    **regression_metrics(task_id, preds_1d[idxs], y_1d[idxs]),
                }
                for gname, idxs in grouped_idx.items()
            }
            group_rmses = [item["rmse"] for item in per_group.values()]
            metrics["group_rmse_mean"] = float(sum(group_rmses) / len(group_rmses))
            metrics["group_rmse_max"] = float(max(group_rmses))
            entity_groups = per_group
    pseudo_groups = None
    if entity_groups is None and n >= PUBLIC_REGRESSION_MIN_ROWS:
        pg_keys = pseudo_group_keys
        if pg_keys is None and x_val is not None and len(x_val) == n:
            pg_keys = build_pseudo_group_keys(task_id, x_val, y_1d)
        if pg_keys is not None and len(pg_keys) == n and all(isinstance(g, str) and g for g in pg_keys):
            pg_idx: dict[str, list[int]] = {}
            for idx, gname in enumerate(pg_keys):
                pg_idx.setdefault(gname, []).append(idx)
            if len(pg_idx) >= 2:
                per_pg = {}
                for gname, idxs in pg_idx.items():
                    err_g = preds_1d[idxs] - y_1d[idxs]
                    per_pg[gname] = {
                        "rows": len(idxs),
                        "rmse": float(np.sqrt(np.mean(err_g * err_g))),
                        "mae": float(np.mean(np.abs(err_g))),
                    }
                pg_rmses = [item["rmse"] for item in per_pg.values()]
                metrics["pseudo_group_rmse_mean"] = float(sum(pg_rmses) / len(pg_rmses))
                metrics["pseudo_group_rmse_max"] = float(max(pg_rmses))
                pseudo_groups = per_pg
    result = {
        "task_id": task_id,
        "rows": n,
        "support": {"rows": n},
        "metrics": metrics,
        "panels": panels,
        "groups": entity_groups,
        "pseudo_groups": pseudo_groups,
    }
    if include_diagnostics:
        err = preds_1d - y_1d
        diag: dict[str, Any] = {
            "mean_bias": round(float(np.mean(err)), 4),
            "abs_err_p95": round(float(np.quantile(np.abs(err), 0.95)), 4),
        }
        if task_id == "C":
            low_mask = y_1d < LOW_RUL_LIMIT
            high_mask = ~low_mask
            diag["low_rul_rmse"] = round(float(np.sqrt(np.mean(err[low_mask] ** 2))), 4) if np.any(low_mask) else None
            diag["low_rul_overestimate_rate"] = round(float(np.mean(err[low_mask] > 0)), 4) if np.any(low_mask) else None
            diag["high_rul_rmse"] = round(float(np.sqrt(np.mean(err[high_mask] ** 2))), 4) if np.any(high_mask) else None
            if x_val is not None and len(x_val) == n:
                # Bucket settings by rounded operating point for concise per-regime error attribution.
                settings_key = np.round(np.asarray(x_val, dtype=np.float64)[:, 21:], 0)
                uniq, inv = np.unique(settings_key, axis=0, return_inverse=True)
                regime_stats = []
                for r_idx in range(min(8, len(uniq))):
                    mask = inv == r_idx
                    if int(np.sum(mask)) >= 10:
                        regime_stats.append({
                            "regime": r_idx,
                            "rows": int(np.sum(mask)),
                            "rmse": round(float(np.sqrt(np.mean(err[mask] ** 2))), 3),
                        })
                regime_stats.sort(key=lambda item: -item["rmse"])
                diag["worst_regimes"] = regime_stats[:4]
        result["diagnostics"] = diag
    return result


def _p95_protected(parent_val: float, cand_val: float) -> bool:
    if not _finite_nonneg(parent_val) or not _finite_nonneg(cand_val):
        return False
    allowed_rise = max(
        float(POLICY["c_positive_error_p95_absolute_rise_max"]),
        float(POLICY["c_positive_error_p95_relative_rise_max"]) * float(parent_val),
    )
    return float(cand_val) - float(parent_val) <= allowed_rise + 1e-12


def _b_mae_protected(parent_mae: float, cand_mae: float) -> bool:
    if not _finite_nonneg(parent_mae) or not _finite_nonneg(cand_mae):
        return False
    denom = max(float(parent_mae), float(POLICY["positive_scale_floor"]))
    return (float(cand_mae) - float(parent_mae)) / denom <= float(POLICY["b_relative_mae_rise_max"]) + 1e-12


def pareto_nasa_rescue_rmse_tol(parent_rmse: float) -> float:
    """Bounded RMSE tolerance allowed when a Task C candidate yields decisive NASA improvement."""
    return min(0.25, 0.005 * float(parent_rmse))


PARETO_NASA_RESCUE_REASONS = frozenset({"adopt_pareto_nasa_rescue", "adopt_pareto_major_rescue"})


def is_pareto_rescue_reason(reason: str | None) -> bool:
    """Return True iff the gate primary_reason represents an accepted Task C Pareto NASA rescue."""
    return str(reason or "") in PARETO_NASA_RESCUE_REASONS


def _coarse_component_family(comp_family: str | None) -> str:
    """Map fine component family names into distinct model-family buckets for heterogeneity checks."""
    fam = str(comp_family or "").strip().lower()
    if fam == "base_mlp" or "mlp" in fam:
        return "mlp"
    if fam.startswith("hgb"):
        return "hgb"
    if fam in ("et", "extratrees", "extra_trees"):
        return "et"
    if fam in ("ridge", "logreg", "linear") or fam.startswith("linear"):
        return "linear"
    return fam


def is_pareto_rescue_eligible_family(
    family: str | None,
    candidate_id: str | None = None,
    *,
    active_components: list[dict[str, Any]] | None = None,
    bundle: Any | None = None,
    min_non_dominant_weight: float = 0.10,
) -> bool:
    """Allow Task C Pareto NASA rescue only for true non-residual heterogeneous ensembles.

    When `active_components` or `bundle` is supplied, inspects actual pruned active components
    and normalized weights, requiring >= 2 distinct coarse model families (e.g. hgb + linear/mlp/et)
    with combined non-dominant weight >= `min_non_dominant_weight` (default 0.10) and zero residual layers.
    """
    fam = str(family or "").strip().lower()
    cid = str(candidate_id or "").strip().lower()
    if fam != "ensemble":
        return False
    if "resid" in fam or "resid" in cid:
        return False

    comp_pairs: list[tuple[str, float]] = []
    if active_components is not None:
        for item in active_components:
            if not isinstance(item, dict):
                continue
            if item.get("residual"):
                return False
            w = float(item.get("weight", 0.0))
            if w > 0.0:
                comp_pairs.append((_coarse_component_family(item.get("family")), w))
    elif bundle is not None and hasattr(bundle, "components"):
        for comp in getattr(bundle, "components", ()):
            if getattr(comp, "is_residual", False):
                return False
            w = float(getattr(comp, "weight", 0.0))
            if w > 0.0:
                comp_pairs.append((_coarse_component_family(getattr(comp, "family", "")), w))
    else:
        return True

    if not comp_pairs:
        return False
    fam_weights: dict[str, float] = {}
    for cfam, w in comp_pairs:
        if not cfam:
            continue
        fam_weights[cfam] = fam_weights.get(cfam, 0.0) + w
    total_w = sum(fam_weights.values())
    if len(fam_weights) < 2 or total_w <= 0.0:
        return False
    non_dominant_share = (total_w - max(fam_weights.values())) / total_w
    return non_dominant_share >= float(min_non_dominant_weight) - 1e-9


def host_primary_gain_ok(
    task_id: str,
    parent_primary: float,
    host_primary: float,
    *,
    local_primary: float | None = None,
    verified_reason: str | None = None,
) -> bool:
    """Unified Stage-3 host adoption primary-metric check matching v12_gate rescue semantics."""
    if task_id == "C" and is_pareto_rescue_reason(verified_reason):
        if not primary_metric_valid("C", parent_primary) or not primary_metric_valid("C", host_primary):
            return False
        pareto_tol = pareto_nasa_rescue_rmse_tol(float(parent_primary))
        if float(host_primary) > float(parent_primary) + pareto_tol + 1e-9:
            return False
        if local_primary is not None and abs(float(host_primary) - float(local_primary)) > 1e-4:
            return False
        return True
    return net_primary_gain(task_id, parent_primary, host_primary)


def v12_gate(
    task_id: str,
    parent_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    *,
    entity_count: int | None = None,
    baseline_eval: dict[str, Any] | None = None,
    allow_nasa_tail_slack: bool = False,
    allow_pareto_nasa_rescue: bool = False,
    allow_pareto_major_low_p95_slack: bool = False,
    candidate_family: str | None = None,
    candidate_id: str | None = None,
    candidate_bundle: Any | None = None,
    active_components: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """V12 non-inferior protection + net primary gain + baseline floor gate."""
    result: dict[str, Any] = {
        "schema_version": 2,
        "decision": "keep_current",
        "primary_reason": "invalid_evidence",
        "gate_config_sha256": V12_GATE_SHA256,
        "mode": "public_rows" if task_id in ("B", "C") and entity_count is None else "v12_local",
    }
    if task_id not in ("A", "B", "C"):
        return result
    rows = parent_eval.get("rows")
    if type(rows) is not int or rows != candidate_eval.get("rows") or rows < POLICY["minimum_rows"]:
        result["primary_reason"] = "insufficient_validation"
        return result

    pm = parent_eval.get("metrics") or {}
    cm = candidate_eval.get("metrics") or {}
    bm = baseline_eval.get("metrics") if baseline_eval is not None else None

    if not meets_baseline_floor(task_id, cm, bm):
        result["primary_reason"] = "below_baseline_floor"
        return result

    primary_key = "macro_f1" if task_id == "A" else "rmse"
    pareto_rescue_active = False
    pareto_rmse_tol = 0.0
    effective_pareto_rescue = bool(allow_pareto_nasa_rescue)
    if effective_pareto_rescue and (
        candidate_family is not None
        or candidate_id is not None
        or candidate_bundle is not None
        or active_components is not None
    ):
        effective_pareto_rescue = is_pareto_rescue_eligible_family(
            candidate_family,
            candidate_id,
            active_components=active_components,
            bundle=candidate_bundle,
        )
    if not net_primary_gain(task_id, pm.get(primary_key), cm.get(primary_key)):
        if task_id == "C" and effective_pareto_rescue:
            p_rmse = pm.get("rmse")
            c_rmse = cm.get("rmse")
            p_nasa = pm.get("nasa_mean")
            c_nasa = cm.get("nasa_mean")
            if (
                primary_metric_valid("C", p_rmse)
                and primary_metric_valid("C", c_rmse)
                and _finite_nonneg(p_nasa)
                and _finite_nonneg(c_nasa)
            ):
                pareto_rmse_tol = pareto_nasa_rescue_rmse_tol(float(p_rmse))
                d_rmse = float(c_rmse) - float(p_rmse)
                nasa_drop = float(p_nasa) - float(c_nasa)
                if d_rmse <= pareto_rmse_tol + 1e-9 and nasa_drop >= max(5000.0, 0.12 * float(p_nasa)):
                    pareto_rescue_active = True
        if not pareto_rescue_active:
            result["primary_reason"] = "no_primary_gain"
            return result

    if task_id == "A":
        support = parent_eval.get("support") or {}
        p_cf1 = pm.get("class_f1") or {}
        c_cf1 = cm.get("class_f1") or {}
        for label in CLASSES:
            if support and support.get(label, 0) < POLICY["minimum_class_support"]:
                continue
            pv, cv = p_cf1.get(label), c_cf1.get(label)
            if not _finite_nonneg(pv) or not _finite_nonneg(cv):
                result["primary_reason"] = "invalid_class_metrics"
                return result
            if float(pv) - float(cv) > float(POLICY["a_class_drop_max"]) + 1e-12:
                result["primary_reason"] = f"a_class_f1_drop:{label}"
                return result
        result.update(decision="adopt_candidate", primary_reason="adopt")
        return result

    # Regression tasks B and C
    if entity_count is not None:
        if type(entity_count) is not int or entity_count < POLICY["minimum_devices"]:
            result["primary_reason"] = "insufficient_entities"
            return result
        p_groups = parent_eval.get("groups")
        c_groups = candidate_eval.get("groups")
        if isinstance(p_groups, dict) and isinstance(c_groups, dict):
            p_gmean = pm.get("group_rmse_mean")
            c_gmean = cm.get("group_rmse_mean")
            if _finite_nonneg(p_gmean) and _finite_nonneg(c_gmean):
                gmean_tol = pareto_rmse_tol + 1e-9 if pareto_rescue_active else 1e-6
                if float(c_gmean) > float(p_gmean) + gmean_tol:
                    result["primary_reason"] = "entity_group_mean_regressed"
                    return result
            rel_max = float(V12_GATE_POLICY["entity_rmse_relative_rise_max"])
            abs_max = float(V12_GATE_POLICY["entity_rmse_absolute_rise_max"])
            for gname, p_item in p_groups.items():
                c_item = c_groups.get(gname)
                if not isinstance(c_item, dict):
                    continue
                pr = float(p_item["rmse"])
                cr = float(c_item["rmse"])
                if cr > pr + max(abs_max, rel_max * pr) + 1e-9:
                    result["primary_reason"] = f"entity_regressed:{gname}"
                    return result
    else:
        if rows < PUBLIC_REGRESSION_MIN_ROWS:
            result["primary_reason"] = "insufficient_public_rows"
            return result

    p_panels = parent_eval.get("panels")
    c_panels = candidate_eval.get("panels")
    if entity_count is None:
        if (
            not isinstance(p_panels, list)
            or not isinstance(c_panels, list)
            or len(p_panels) != 2
            or len(c_panels) != 2
            or [p.get("rows") for p in p_panels] != [p.get("rows") for p in c_panels]
            or sum(p.get("rows", 0) for p in p_panels) != rows
        ):
            result["primary_reason"] = "invalid_public_panels"
            return result
        panel_rmse_tol = pareto_rmse_tol + 1e-9 if pareto_rescue_active else 1e-9
        for idx, (pp, cp) in enumerate(zip(p_panels, c_panels, strict=True)):
            ppm, cpm = pp.get("metrics") or {}, cp.get("metrics") or {}
            if not primary_metric_valid(task_id, ppm.get("rmse")) or not primary_metric_valid(task_id, cpm.get("rmse")):
                result["primary_reason"] = "invalid_public_metrics"
                return result
            if float(cpm["rmse"]) > float(ppm["rmse"]) + panel_rmse_tol:
                result["primary_reason"] = f"panel_{idx}_rmse_regressed"
                return result
        p_pseudo = parent_eval.get("pseudo_groups")
        c_pseudo = candidate_eval.get("pseudo_groups")
        if isinstance(p_pseudo, dict) and isinstance(c_pseudo, dict) and len(p_pseudo) >= 2:
            p_pgmean = pm.get("pseudo_group_rmse_mean")
            c_pgmean = cm.get("pseudo_group_rmse_mean")
            if _finite_nonneg(p_pgmean) and _finite_nonneg(c_pgmean):
                base_pg_tol = max(0.5, 0.01 * float(p_pgmean))
                pgmean_tol = max(pareto_rmse_tol + 1e-9, base_pg_tol) if pareto_rescue_active else base_pg_tol
                if float(c_pgmean) > float(p_pgmean) + pgmean_tol:
                    result["primary_reason"] = "pseudo_group_mean_regressed"
                    return result
            rel_max = float(V12_GATE_POLICY["entity_rmse_relative_rise_max"])
            abs_max = float(V12_GATE_POLICY["entity_rmse_absolute_rise_max"])
            for gname, p_item in p_pseudo.items():
                c_item = c_pseudo.get(gname)
                if not isinstance(c_item, dict):
                    continue
                pr = float(p_item["rmse"])
                cr = float(c_item["rmse"])
                if cr > pr + max(abs_max, rel_max * pr) + 1e-9:
                    result["primary_reason"] = f"pseudo_group_regressed:{gname}"
                    return result

    if task_id == "B":
        if not _b_mae_protected(pm.get("mae"), cm.get("mae")):
            result["primary_reason"] = "b_mae_regressed"
            return result
        if entity_count is None:
            for idx, (pp, cp) in enumerate(zip(p_panels, c_panels, strict=True)):
                if not _b_mae_protected(pp["metrics"].get("mae"), cp["metrics"].get("mae")):
                    result["primary_reason"] = f"panel_{idx}_mae_regressed"
                    return result
        result.update(decision="adopt_candidate", primary_reason="adopt")
        return result

    # Task C protections: global P95, panel P95, NASA mean, low-RUL P95
    if pareto_rescue_active:
        p_gp95 = pm.get("positive_error_p95")
        c_gp95 = cm.get("positive_error_p95")
        if not _finite_nonneg(p_gp95) or not _finite_nonneg(c_gp95):
            result["primary_reason"] = "c_p95_regressed"
            return result
        if float(c_gp95) > float(p_gp95) + 1e-9:
            result["primary_reason"] = "c_p95_regressed"
            return result
        if entity_count is None:
            for idx, (pp, cp) in enumerate(zip(p_panels, c_panels, strict=True)):
                pp95 = pp["metrics"].get("positive_error_p95")
                cp95 = cp["metrics"].get("positive_error_p95")
                if not _finite_nonneg(pp95) or not _finite_nonneg(cp95) or float(cp95) > float(pp95) + 1e-9:
                    result["primary_reason"] = f"panel_{idx}_p95_regressed"
                    return result
    else:
        if not _p95_protected(pm.get("positive_error_p95"), cm.get("positive_error_p95")):
            result["primary_reason"] = "c_p95_regressed"
            return result
        if entity_count is None:
            for idx, (pp, cp) in enumerate(zip(p_panels, c_panels, strict=True)):
                if not _p95_protected(pp["metrics"].get("positive_error_p95"), cp["metrics"].get("positive_error_p95")):
                    result["primary_reason"] = f"panel_{idx}_p95_regressed"
                    return result
    if not _finite_nonneg(pm.get("nasa_mean")) or not _finite_nonneg(cm.get("nasa_mean")):
        result["primary_reason"] = "c_tail_evidence_invalid"
        return result
    if float(cm["nasa_mean"]) > float(pm["nasa_mean"]) + 1e-9:
        result["primary_reason"] = "c_nasa_mean_worsened"
        return result
    low_rows = pm.get("low_rul_rows", 0)
    if type(low_rows) is int and low_rows >= MINIMUM_LOW_RUL_ROWS:
        p_low = pm.get("low_rul_positive_error_p95")
        c_low = cm.get("low_rul_positive_error_p95")
        if not _finite_nonneg(p_low) or not _finite_nonneg(c_low):
            result["primary_reason"] = "c_tail_evidence_invalid"
            return result
        if float(c_low) > float(p_low) + 1e-9:
            nasa_drop = float(pm["nasa_mean"]) - float(cm["nasa_mean"])
            gp95_non_worse = float(cm["positive_error_p95"]) <= float(pm["positive_error_p95"]) + 1e-9
            cond_slack = min(0.5, 0.0075 * float(p_low))
            if (
                not pareto_rescue_active
                and allow_nasa_tail_slack
                and nasa_drop >= max(2000.0, 0.05 * float(pm["nasa_mean"]))
                and gp95_non_worse
                and (float(c_low) - float(p_low)) <= cond_slack + 1e-9
            ):
                result.update(decision="adopt_candidate", primary_reason="adopt_cond_nasa_tail")
                return result
            if (
                pareto_rescue_active
                and allow_pareto_major_low_p95_slack
                and nasa_drop >= max(15_000.0, 0.25 * float(pm["nasa_mean"]))
                and gp95_non_worse
                and (float(c_low) - float(p_low)) <= min(1.5, 0.025 * float(p_low)) + 1e-9
            ):
                result.update(decision="adopt_candidate", primary_reason="adopt_pareto_major_rescue")
                return result
            result["primary_reason"] = "c_low_rul_tail_worsened"
            return result

    if pareto_rescue_active:
        result.update(decision="adopt_candidate", primary_reason="adopt_pareto_nasa_rescue")
    else:
        result.update(decision="adopt_candidate", primary_reason="adopt")
    return result


def candidate_rank_key(task_id: str, candidate_entry: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic ranking key for selecting best candidate (smaller tuple is better)."""
    metrics = candidate_entry["eval"]["metrics"]
    if task_id == "A":
        return (-round(float(metrics["macro_f1"]), 10), -round(float(metrics["accuracy"]), 10), candidate_entry["candidate_id"])
    if task_id == "B":
        return (round(float(metrics["rmse"]), 10), round(float(metrics["mae"]), 10), candidate_entry["candidate_id"])
    nasa = max(0.0, float(metrics.get("nasa_mean", 0.0)))
    c_score = float(metrics["rmse"]) + 2.5 * math.log1p(nasa)
    return (
        round(c_score, 6),
        round(float(metrics["rmse"]), 10),
        round(nasa, 6),
        candidate_entry["candidate_id"],
    )


def compact_candidate_table(
    task_id: str,
    parent_eval: dict[str, Any],
    evaluated_candidates: list[dict[str, Any]],
    *,
    max_rows: int = 4,
    required_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build a compact comparison table of local race candidates for the 27B prompt.

    Guarantees that every candidate ID in `required_ids` (if present in `evaluated_candidates`)
    has a corresponding metric row in the returned table.
    """
    pm = parent_eval["metrics"]
    eligible = sorted([c for c in evaluated_candidates if c["gate"]["decision"] == "adopt_candidate"],
                      key=lambda c: candidate_rank_key(task_id, c))
    rejected = sorted([c for c in evaluated_candidates if c["gate"]["decision"] != "adopt_candidate"],
                      key=lambda c: candidate_rank_key(task_id, c))
    ordered = eligible[:max_rows] if eligible else rejected[: min(2, max_rows)]

    if required_ids:
        by_id = {c["candidate_id"]: c for c in evaluated_candidates}
        included = {c["candidate_id"] for c in ordered}
        for req_id in required_ids:
            if req_id not in included and req_id in by_id:
                ordered.append(by_id[req_id])
                included.add(req_id)

    rows = []
    for c in ordered:
        cm = c["eval"]["metrics"]
        entry: dict[str, Any] = {
            "id": c["candidate_id"],
            "ok": c["gate"]["decision"] == "adopt_candidate",
            "why": c["gate"]["primary_reason"],
        }
        if task_id == "A":
            min_cls_delta = min(cm["class_f1"][k] - pm["class_f1"][k] for k in CLASSES)
            entry.update(
                f1=round(float(cm["macro_f1"]), 4),
                df1=round(float(cm["macro_f1"] - pm["macro_f1"]), 4),
                min_cd=round(float(min_cls_delta), 4),
            )
        elif task_id == "B":
            entry.update(
                rmse=round(float(cm["rmse"]), 2),
                d_rmse=round(float(cm["rmse"] - pm["rmse"]), 2),
                mae=round(float(cm["mae"]), 2),
            )
            if cm.get("group_rmse_mean") is not None:
                entry["g_mean"] = round(float(cm["group_rmse_mean"]), 2)
        else:
            d_rmse_val = round(float(cm["rmse"] - pm["rmse"]), 2)
            p_over = pm.get("nasa_over_mean")
            c_over = cm.get("nasa_over_mean")
            p_under = pm.get("nasa_under_mean")
            c_under = cm.get("nasa_under_mean")
            p_lp95 = pm.get("low_rul_positive_error_p95")
            c_lp95 = cm.get("low_rul_positive_error_p95")
            entry.update(
                rmse=round(float(cm["rmse"]), 2),
                d_rmse=d_rmse_val,
                d_rmse_cycles=d_rmse_val,
                nasa=round(float(cm["nasa_mean"]), 0),
                d_nasa_over=round(float(c_over - p_over), 1) if (c_over is not None and p_over is not None) else None,
                d_nasa_under=round(float(c_under - p_under), 1) if (c_under is not None and p_under is not None) else None,
                low_p95=round(float(c_lp95), 1) if c_lp95 is not None else None,
                d_low_rul_p95_cycles=(
                    round(float(c_lp95 - p_lp95), 2) if (c_lp95 is not None and p_lp95 is not None) else None
                ),
            )
            if cm.get("group_rmse_mean") is not None:
                entry["g_mean"] = round(float(cm["group_rmse_mean"]), 2)
        rows.append(entry)
    return rows
