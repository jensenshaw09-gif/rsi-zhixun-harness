"""Fast, deterministic hybrid model engine for Tasks A, B, and C.

Preserves official BaseMLP compatibility for Round-1 initialization,
safety-floor ensembling, and deterministic serialization alongside sklearn
models within strict single-thread CPU and wall-time budgets.
"""

from __future__ import annotations

from array import array
import copy
from dataclasses import dataclass, field
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickle
import struct
import sys
import tempfile
import time
from typing import Any
import warnings
import zipfile

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_env_key, "1")

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

from .hybrid_features import (
    B_PURE_DIMLESS_IN_V15_IDX,
    CLASSES,
    FEATURE_DIMS,
    TASKS,
    TaskAFeatureTransformer,
    TaskBFeatureTransformer,
    TaskCFeatureTransformer,
    build_pseudo_group_keys,
    extract_one_list,
    task_a_aligned_shift_transform,
    train_only_chronological_shift,
    unlabeled_covariate_shift,
)

HYBRID_BUNDLE_FORMAT = "contest.hybrid-bundle.v1"
HYBRID_MODEL_FILENAME = "hybrid_model.pkl"
BASE_CHECKPOINT_FILENAME = "checkpoint.npz"
MAX_COMPONENTS = 8
MAX_ACTIVE_TREES = 4
MAX_BUNDLE_PICKLE_BYTES = 1_180_000
MIN_COMPONENT_WEIGHT = 0.02

DEFAULT_PHASE1_CONFIG: dict[str, bool] = {
    "enable_c_manifold": True,
    "enable_c_y_cap": True,
    "enable_c_dual_tail_models": True,
    "enable_c_risk_adjuster": True,
    "enable_c_oof_risk_relax": True,
    "enable_c_asym_oof": True,
    "enable_c_strict_infold_asym_oof": False,
    "enable_c_extratrees": False,
    "enable_tree_bloat_guard": True,
    "enable_b_gdro": True,
    "enable_b_pure_dimless": True,
    "enable_b_regime_corr": True,
    "enable_b_pure_cluster": False,
    "enable_b_regime_pure_cluster": False,
    "enable_a_aligned_shift": True,
    "enable_a_train_only_chrono_shift": False,
    "enable_a_hgb": False,
    "enable_iw_drift": True,
    "enable_simplex_opt": True,
    "enable_drift_router": True,
    "allow_b_parent_residual": True,
}


def _resolve_phase1_config(phase1_config: dict[str, Any] | None) -> dict[str, bool]:
    cfg = dict(DEFAULT_PHASE1_CONFIG)
    if phase1_config:
        for k in cfg:
            if k in phase1_config:
                cfg[k] = bool(phase1_config[k])
    return cfg

_PACK_BY_DATASET = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
_DEFAULT_BASELINE_ROOTS = (
    Path("/opt/official-baselines"),
    Path(r"D:\比赛资料\训练包及baseline"),
)


class _FallbackBaseMLP:
    """Minimal compatible BaseMLP reader/predictor when baselines package is absent."""

    PARAMETERS = ("w1", "b1", "w2", "b2")
    FORMAT = "contest.cpu-mlp.v1"
    MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.first: dict[str, np.ndarray] = {}
        self.second: dict[str, np.ndarray] = {}
        self.mean: np.ndarray = np.empty(0)
        self.scale: np.ndarray = np.empty(0)
        self.meta: dict[str, Any] = {}

    @classmethod
    def load(cls, path: str | Path) -> "_FallbackBaseMLP":
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > cls.MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        with np.load(path, allow_pickle=False) as arrays:
            obj = cls()
            obj.meta = json.loads(str(arrays["metadata"]))
            obj.params = {k: arrays[k].copy() for k in cls.PARAMETERS}
            obj.first = {k: arrays["adam_first_" + k].copy() for k in cls.PARAMETERS}
            obj.second = {k: arrays["adam_second_" + k].copy() for k in cls.PARAMETERS}
            obj.mean = arrays["mean"].copy()
            obj.scale = arrays["scale"].copy()
        obj.validate()
        return obj

    def validate(self) -> None:
        if self.meta.get("format") != self.FORMAT:
            raise ValueError("unsupported checkpoint format")

    def normalized(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.isfinite(x).all():
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10.0, 10.0)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits = logits - logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        return np.maximum(0.0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int) -> list[float]:
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        x_norm = self.normalized(x)
        target = (
            (y - self.meta["target_mean"]) / self.meta["target_scale"]
            if self.meta["task"] == "regression"
            else y
        )
        losses = []
        for _ in range(epochs):
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x_norm))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                idx = order[start : start + self.meta["batch_size"]]
                batch, expected = x_norm[idx], target[idx]
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits = logits - logits.max(axis=1, keepdims=True)
                    probs = np.exp(logits)
                    probs /= probs.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probs[np.arange(len(idx)), expected], 1e-300)).sum())
                    delta = probs
                    delta[np.arange(len(idx)), expected] -= 1.0
                    delta /= len(idx)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2.0 * error / len(idx))[:, None]
                grads = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                h_delta = (delta @ self.params["w2"].T) * (1.0 - hidden ** 2)
                grads["w1"] = batch.T @ h_delta
                grads["b1"] = h_delta.sum(axis=0)
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                self.meta["steps"] += 1
                clip = min(1.0, 5.0 / max(norm, 1e-12))
                for name, grad in grads.items():
                    grad = grad * clip
                    self.first[name] = 0.9 * self.first[name] + 0.1 * grad
                    self.second[name] = 0.999 * self.second[name] + 0.001 * (grad ** 2)
                    first = self.first[name] / (1.0 - 0.9 ** self.meta["steps"])
                    second = self.second[name] / (1.0 - 0.999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
            self.meta["epochs"] += 1
            losses.append(loss_sum / len(x_norm))
        return losses

    def save(self, path: str | Path) -> None:
        arrays = {
            **self.params,
            **{"adam_first_" + k: v for k, v in self.first.items()},
            **{"adam_second_" + k: v for k, v in self.second.items()},
            "mean": self.mean,
            "scale": self.scale,
            "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False)),
        }
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())


def _resolve_baseline_model_class(dataset_key: str, baseline_dir: str | Path | None = None):
    candidates: list[Path] = []
    if baseline_dir is not None:
        base = Path(baseline_dir)
        candidates.extend([base / "baselines", base / _PACK_BY_DATASET[dataset_key] / "baselines", base])
    for root in _DEFAULT_BASELINE_ROOTS:
        candidates.append(root / _PACK_BY_DATASET[dataset_key] / "baselines")

    for directory in candidates:
        model_file = directory / "model.py"
        if model_file.is_file():
            namespace = f"_hybrid_official_baseline_{dataset_key}"
            if namespace in sys.modules:
                return importlib.import_module(f"{namespace}.model").Model
            init_file = directory / "__init__.py"
            if init_file.is_file():
                spec = importlib.util.spec_from_file_location(
                    namespace, init_file, submodule_search_locations=[str(directory)]
                )
                package = importlib.util.module_from_spec(spec)
                sys.modules[namespace] = package
                spec.loader.exec_module(package)
                return importlib.import_module(f"{namespace}.model").Model
    return _FallbackBaseMLP


def load_base_mlp(dataset_key: str, checkpoint_path: str | Path, baseline_dir: str | Path | None = None):
    model_cls = _resolve_baseline_model_class(dataset_key, baseline_dir)
    return model_cls.load(checkpoint_path)


def _clone_base_mlp(mlp: Any) -> Any:
    return copy.deepcopy(mlp)


@dataclass
class HybridComponent:
    name: str
    family: str
    weight: float
    estimator: Any = None
    transformer: Any = None
    target_transform: str = "identity"
    transform_mode: str = "default"
    coef: np.ndarray | None = None
    intercept: np.ndarray | float | None = None
    classes: tuple[int, ...] | None = None
    mlp_override: Any = None
    is_residual: bool = False
    y_cap: float | None = None

    def to_payload(self) -> dict[str, Any]:
        mlp_ov = self.mlp_override
        if mlp_ov is not None and hasattr(mlp_ov, "_fast_mlp_cache"):
            mlp_ov = copy.copy(mlp_ov)
            mlp_ov.__dict__ = {k: v for k, v in mlp_ov.__dict__.items() if k != "_fast_mlp_cache"}
        estimator = self.estimator
        if (
            estimator is not None
            and self.coef is not None
            and self.intercept is not None
            and (
                self.family == "ridge"
                or (self.family == "logreg" and self.classes is not None)
                or isinstance(estimator, Ridge)
                or (isinstance(estimator, LogisticRegression) and self.classes is not None)
            )
        ):
            estimator = None
        return {
            "name": self.name,
            "family": self.family,
            "weight": float(self.weight),
            "estimator": estimator,
            "transformer": self.transformer,
            "target_transform": self.target_transform,
            "transform_mode": self.transform_mode,
            "coef": self.coef,
            "intercept": self.intercept,
            "classes": self.classes,
            "mlp_override": mlp_ov,
            "is_residual": bool(self.is_residual),
            "y_cap": self.y_cap,
        }

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> "HybridComponent":
        payload = dict(data)
        payload.setdefault("is_residual", False)
        payload.setdefault("y_cap", None)
        return cls(**payload)


@dataclass
class HybridBundle:
    dataset_key: str
    task: str
    family: str
    round_index: int
    base_mlp: Any
    components: list[HybridComponent] = field(default_factory=list)
    base_mlp_bytes: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    post_refiner: dict[str, Any] | None = None
    risk_adjuster: dict[str, Any] | None = None
    y_cap: float | None = None

    @property
    def is_plain_base_mlp(self) -> bool:
        return (
            len(self.components) == 1
            and self.components[0].family == "base_mlp"
            and self.components[0].mlp_override is None
            and self.post_refiner is None
            and self.risk_adjuster is None
            and self.y_cap is None
        )

    def summary(self) -> dict[str, Any]:
        return {
            "format": HYBRID_BUNDLE_FORMAT,
            "dataset_key": self.dataset_key,
            "task": self.task,
            "family": self.family,
            "round_index": self.round_index,
            "components": [
                {"name": c.name, "family": c.family, "weight": round(float(c.weight), 6)}
                for c in self.components
            ],
            "base_mlp_epochs": int(self.base_mlp.meta.get("epochs", 0)),
            "base_mlp_steps": int(self.base_mlp.meta.get("steps", 0)),
        }


def _break_classification_ties(probs: np.ndarray) -> np.ndarray:
    """Ensure finite probabilities summing to 1 with a strictly unique row argmax."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.where(np.isfinite(probs) & (probs >= 0.0), probs, 0.0)
    row_sums = probs.sum(axis=1, keepdims=True)
    bad = row_sums[:, 0] <= 0.0
    if np.any(bad):
        probs[bad] = 1.0 / probs.shape[1]
        row_sums = probs.sum(axis=1, keepdims=True)
    probs = probs / row_sums
    for i in range(len(probs)):
        row = probs[i]
        winner = int(np.argmax(row))
        top = float(row[winner])
        tie_mask = row == top
        if np.sum(tie_mask) > 1:
            for j in range(len(row)):
                if j != winner and row[j] == top:
                    row[j] = math.nextafter(top, 0.0)
            row /= row.sum()
    return probs


def _predict_logreg_fast(comp: HybridComponent, x_trans: np.ndarray) -> np.ndarray:
    classes = comp.classes
    coef = comp.coef
    intercept = comp.intercept
    n = len(x_trans)
    if coef is None or intercept is None or classes is None:
        probs_partial = comp.estimator.predict_proba(x_trans)
        classes = tuple(int(c) for c in comp.estimator.classes_)
    else:
        if len(classes) == 2:
            logits = np.clip(x_trans @ coef[0] + intercept[0], -500.0, 500.0)
            p1 = 1.0 / (1.0 + np.exp(-logits))
            probs_partial = np.column_stack((1.0 - p1, p1))
        else:
            logits = x_trans @ coef.T + intercept
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs_partial = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if len(classes) == 6 and classes == (0, 1, 2, 3, 4, 5):
        return probs_partial
    full = np.zeros((n, 6), dtype=np.float64)
    for col_idx, cls_idx in enumerate(classes):
        full[:, cls_idx] = probs_partial[:, col_idx]
    return full


def _transform_for_component(dataset_key: str, comp: HybridComponent, x: np.ndarray) -> np.ndarray:
    if dataset_key == "A":
        return comp.transformer.transform(x)
    if dataset_key == "B":
        if comp.transform_mode == "scaled":
            return comp.transformer.transform_scaled(x)
        if comp.transform_mode == "v15_scaled":
            return comp.transformer.transform_v15_scaled(x)
        if comp.transform_mode == "v15_raw":
            return comp.transformer.transform_v15_raw(x)
        if comp.transform_mode == "pure_dimless":
            return comp.transformer.transform_pure_dimless(x)
        return comp.transformer.transform_raw(x)
    if comp.transform_mode == "quad":
        return comp.transformer.transform_quad(x)
    if comp.transform_mode == "quad_hi":
        return comp.transformer.transform_quad_hi(x)
    if comp.transform_mode == "quad_manifold":
        return comp.transformer.transform_quad_manifold(x)
    if comp.transform_mode == "hgb_hi":
        return comp.transformer.transform_hgb_hi(x)
    if comp.transform_mode == "hgb_manifold":
        return comp.transformer.transform_hgb_manifold(x)
    return comp.transformer.transform_hgb(x)


def _predict_hgb_clf_batch(comp: HybridComponent, x_trans: np.ndarray) -> np.ndarray:
    probs_partial = np.asarray(comp.estimator.predict_proba(x_trans), dtype=np.float64)
    classes = comp.classes if comp.classes is not None else tuple(int(c) for c in comp.estimator.classes_)
    if len(classes) == 6 and classes == (0, 1, 2, 3, 4, 5):
        return probs_partial
    full = np.zeros((len(x_trans), 6), dtype=np.float64)
    for col_idx, cls_idx in enumerate(classes):
        full[:, cls_idx] = probs_partial[:, col_idx]
    return full


def _predict_component(bundle: HybridBundle, comp: HybridComponent, x: np.ndarray) -> np.ndarray:
    if comp.family == "base_mlp":
        mlp = comp.mlp_override if comp.mlp_override is not None else bundle.base_mlp
        pred_mlp = mlp.predict(x)
        if comp.y_cap is not None and not comp.is_residual and bundle.dataset_key != "A":
            return np.minimum(pred_mlp, float(comp.y_cap))
        return pred_mlp

    x_trans = _transform_for_component(bundle.dataset_key, comp, x)
    if bundle.dataset_key == "A":
        if comp.family.startswith("hgb") or isinstance(comp.estimator, HistGradientBoostingClassifier):
            return _predict_hgb_clf_batch(comp, x_trans)
        return _predict_logreg_fast(comp, x_trans)

    if comp.coef is not None and comp.intercept is not None:
        raw = x_trans @ comp.coef + float(comp.intercept)
    else:
        raw = comp.estimator.predict(x_trans)

    if comp.target_transform == "log1p" and not comp.is_residual:
        pred = np.expm1(np.clip(raw, 0.0, 12.0))
    elif comp.target_transform == "sqrt" and not comp.is_residual:
        clamped = np.maximum(0.0, raw)
        pred = clamped * clamped
    else:
        pred = raw
    arr = np.asarray(pred, dtype=np.float64)
    if comp.is_residual:
        return arr
    arr = np.maximum(0.0, arr)
    if comp.y_cap is not None:
        arr = np.minimum(arr, float(comp.y_cap))
    return arr


def _apply_risk_adjuster_batch(
    mu: np.ndarray,
    convex_preds: list[tuple[float, np.ndarray]],
    ra: dict[str, Any],
    arr: np.ndarray,
) -> np.ndarray:
    if len(convex_preds) >= 2:
        total_cw = sum(w for w, _ in convex_preds)
        if total_cw > 0.0:
            mu_c = np.zeros(len(arr), dtype=np.float64)
            for w, p in convex_preds:
                mu_c += (w / total_cw) * p
            var_c = np.zeros(len(arr), dtype=np.float64)
            for w, p in convex_preds:
                diff = p - mu_c
                var_c += (w / total_cw) * (diff * diff)
            sigma_ens = np.sqrt(np.maximum(0.0, var_c))
        else:
            sigma_ens = np.zeros(len(arr), dtype=np.float64)
    else:
        sigma_ens = np.zeros(len(arr), dtype=np.float64)

    transformer = ra.get("transformer")
    if transformer is not None:
        r_recon, d_regime = transformer.manifold_signals(arr)
    else:
        r_recon = np.zeros(len(arr), dtype=np.float64)
        d_regime = np.zeros(len(arr), dtype=np.float64)

    split_thr = float(ra.get("split_threshold", 180.0))
    high_thr = float(ra.get("high_threshold", 250.0))
    lam_s = float(ra.get("lambda_sigma", 0.0))
    lam_r = float(ra.get("lambda_recon", 0.0))
    delta_max = float(ra.get("delta_max", 12.0))
    lam_hi_s = float(ra.get("lambda_hi_sigma", 0.0))
    delta_hi_max = float(ra.get("delta_hi_max", 20.0))
    d_ood_thr = float(ra.get("d_regime_ood_thr", 4.0))
    ood_slope = float(ra.get("ood_upper_slope", 0.0))
    ood_max_pull = float(ra.get("ood_max_pull", 25.0))
    sigma_hi_thr = float(ra.get("sigma_hi_thr", 0.0))

    low_mask = mu < split_thr
    high_mask = mu >= high_thr
    shift_low = np.clip(lam_s * sigma_ens + lam_r * r_recon, 0.0, delta_max)
    ood_pull = np.clip(ood_slope * np.maximum(0.0, d_regime - d_ood_thr), 0.0, ood_max_pull)
    hi_cap = max(delta_hi_max, ood_max_pull)
    if sigma_hi_thr > 0.0:
        hi_sigma_term = np.where((sigma_ens > sigma_hi_thr) | (d_regime > d_ood_thr), lam_hi_s * sigma_ens, 0.0)
    else:
        hi_sigma_term = lam_hi_s * sigma_ens
    shift_hi = np.clip(hi_sigma_term + ood_pull, 0.0, hi_cap)
    return np.where(
        low_mask,
        np.maximum(0.0, mu - shift_low),
        np.where(high_mask, np.maximum(0.0, mu - shift_hi), np.maximum(0.0, mu - ood_pull)),
    )


def _apply_post_refiner_batch(out: np.ndarray, ref: dict[str, Any], arr: np.ndarray) -> np.ndarray:
    c_a, c_b = int(ref["pair"][0]), int(ref["pair"][1])
    if c_a == c_b or not (0 <= c_a < 6 and 0 <= c_b < 6):
        return out
    winners = np.argmax(out, axis=1)
    mask = (winners == c_a) | (winners == c_b)
    if not np.any(mask):
        return out
    temp = float(ref["temp"])
    coef = np.asarray(ref["coef"], dtype=np.float64)
    intercept = np.asarray(ref["intercept"], dtype=np.float64)
    x_ref = ref["transformer"].transform(arr[mask])
    s_a = x_ref @ coef[c_a] + float(intercept[c_a])
    s_b = x_ref @ coef[c_b] + float(intercept[c_b])
    z_a = temp * s_a
    z_b = temp * s_b
    m = np.maximum(z_a, z_b)
    e_a = np.exp(z_a - m)
    e_b = np.exp(z_b - m)
    denom = e_a + e_b
    p_a = e_a / denom
    p_b = e_b / denom
    out = out.copy()
    mass = np.maximum(0.0, out[mask, c_a]) + np.maximum(0.0, out[mask, c_b])
    out[mask, c_a] = mass * p_a
    out[mask, c_b] = mass * p_b
    return out


def predict_batch(bundle: HybridBundle, x: np.ndarray) -> np.ndarray:
    """Fast vectorized batch prediction returning (N, 6) for A or (N,) for B/C."""
    expected_dim = FEATURE_DIMS[bundle.dataset_key]
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != expected_dim or not len(arr):
        raise ValueError(f"expected non-empty (N, {expected_dim}) matrix")
    if not np.isfinite(arr).all():
        raise ValueError("input matrix contains non-finite values")

    convex_preds: list[tuple[float, np.ndarray]] = []
    if not bundle.components:
        out = bundle.base_mlp.predict(arr)
    elif bundle.dataset_key == "A":
        out = np.zeros((len(arr), 6), dtype=np.float64)
        for comp in bundle.components:
            out += comp.weight * _predict_component(bundle, comp, arr)
    else:
        need_convex = bundle.risk_adjuster is not None and bundle.dataset_key == "C"
        out = np.zeros(len(arr), dtype=np.float64)
        for comp in bundle.components:
            part = _predict_component(bundle, comp, arr)
            if need_convex and not comp.is_residual:
                convex_preds.append((float(comp.weight), part))
            out += comp.weight * part

    if bundle.dataset_key == "A":
        if bundle.post_refiner is not None:
            out = _apply_post_refiner_batch(out, bundle.post_refiner, arr)
        return _break_classification_ties(out)
    out = np.where(np.isfinite(out), np.maximum(0.0, out), 0.0)
    if bundle.y_cap is not None:
        out = np.minimum(out, float(bundle.y_cap))
    if bundle.risk_adjuster is not None and bundle.dataset_key == "C":
        out = _apply_risk_adjuster_batch(out, convex_preds, bundle.risk_adjuster, arr)
        if bundle.y_cap is not None:
            out = np.minimum(out, float(bundle.y_cap))
    return out


def _compile_hgb_trees(est: Any) -> tuple[float, tuple[tuple[tuple[bool, int, float, int, int], ...], ...]] | None:
    """Compile HistGradientBoostingRegressor trees to plain Python tuples for fast single-row eval."""
    predictors = getattr(est, "_predictors", None)
    baseline = getattr(est, "_baseline_prediction", None)
    loss_name = getattr(est, "loss", "squared_error")
    if (
        not predictors
        or baseline is None
        or loss_name not in ("squared_error", "absolute_error", "quantile")
    ):
        return None
    base = float(np.asarray(baseline).ravel()[0])
    trees = []
    for pred_group in predictors:
        if len(pred_group) != 1:
            return None
        nodes = pred_group[0].nodes
        compiled = []
        for n in nodes:
            if n["is_categorical"]:
                return None
            if n["is_leaf"]:
                compiled.append((True, 0, float(n["value"]), 0, 0))
            else:
                compiled.append(
                    (False, int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]))
                )
        trees.append(tuple(compiled))
    return base, tuple(trees)


def _predict_hgb_one_compiled(
    compiled: tuple[float, tuple[tuple[tuple[bool, int, float, int, int], ...], ...]],
    row: list[float],
) -> float:
    total, trees = compiled
    for nodes in trees:
        idx = 0
        while True:
            is_leaf, fidx, thr, left, right = nodes[idx]
            if is_leaf:
                total += thr
                break
            idx = left if row[fidx] <= thr else right
    return total


def _compile_hgb_clf_trees(
    est: Any,
    classes: tuple[int, ...] | None = None,
) -> tuple[
    tuple[int, ...],
    tuple[float, ...],
    tuple[tuple[tuple[tuple[bool, int, float, int, int], ...], ...], ...],
] | None:
    """Compile HistGradientBoostingClassifier trees to plain Python tuples for fast single-row eval."""
    predictors = getattr(est, "_predictors", None)
    baseline = getattr(est, "_baseline_prediction", None)
    est_classes = classes if classes is not None else tuple(int(c) for c in getattr(est, "classes_", ()))
    if not predictors or baseline is None or len(est_classes) < 2:
        return None
    base_arr = np.asarray(baseline, dtype=np.float64).ravel()
    n_tpi = len(predictors[0])
    if len(base_arr) != n_tpi:
        return None
    if len(est_classes) == 2 and n_tpi != 1:
        return None
    if len(est_classes) > 2 and n_tpi != len(est_classes):
        return None
    iters = []
    for pred_group in predictors:
        if len(pred_group) != n_tpi:
            return None
        group_trees = []
        for pred in pred_group:
            nodes = pred.nodes
            compiled = []
            for n in nodes:
                if n["is_categorical"]:
                    return None
                if n["is_leaf"]:
                    compiled.append((True, 0, float(n["value"]), 0, 0))
                else:
                    compiled.append(
                        (False, int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]))
                    )
            group_trees.append(tuple(compiled))
        iters.append(tuple(group_trees))
    return est_classes, tuple(float(v) for v in base_arr), tuple(iters)


def _predict_hgb_clf_one_compiled(
    compiled: tuple[
        tuple[int, ...],
        tuple[float, ...],
        tuple[tuple[tuple[tuple[bool, int, float, int, int], ...], ...], ...],
    ],
    row: list[float],
) -> list[float]:
    classes, base, iters = compiled
    n_tpi = len(base)
    scores = list(base)
    for group_trees in iters:
        for k in range(n_tpi):
            nodes = group_trees[k]
            idx = 0
            while True:
                is_leaf, fidx, thr, left, right = nodes[idx]
                if is_leaf:
                    scores[k] += thr
                    break
                idx = left if row[fidx] <= thr else right
    if len(classes) == 2:
        z = scores[0]
        if z > 500.0:
            z = 500.0
        elif z < -500.0:
            z = -500.0
        p1 = 1.0 / (1.0 + math.exp(-z))
        probs_partial = [1.0 - p1, p1]
    else:
        m_log = max(scores)
        exps = [math.exp(v - m_log) for v in scores]
        s_exp = sum(exps)
        probs_partial = [e / s_exp for e in exps]
    if len(classes) == 6 and classes == (0, 1, 2, 3, 4, 5):
        return probs_partial
    full = [0.0] * 6
    for cls_idx, prob in zip(classes, probs_partial):
        full[cls_idx] = prob
    return full


def _compile_et_trees(
    est: Any,
) -> tuple[float, tuple[tuple[tuple[bool, int, float, int, int], ...], ...]] | None:
    """Compile ExtraTreesRegressor/RandomForestRegressor trees to plain Python tuples."""
    estimators = getattr(est, "estimators_", None)
    if not estimators:
        return None
    trees = []
    for dt in estimators:
        t = getattr(dt, "tree_", None)
        if t is None:
            return None
        c_left = t.children_left
        c_right = t.children_right
        feat = t.feature
        thr = t.threshold
        val = t.value
        compiled = []
        for i in range(t.node_count):
            left_i = int(c_left[i])
            if left_i == -1:
                compiled.append((True, 0, float(val[i, 0, 0]), 0, 0))
            else:
                compiled.append((False, int(feat[i]), float(thr[i]), left_i, int(c_right[i])))
        trees.append(tuple(compiled))
    return 1.0 / float(len(trees)), tuple(trees)


def _predict_et_one_compiled(
    compiled: tuple[float, tuple[tuple[tuple[bool, int, float, int, int], ...], ...]],
    row: list[float],
) -> float:
    inv_n, trees = compiled
    # Match sklearn DecisionTreeRegressor float32 DTYPE comparison semantics exactly
    row32 = array("f", row)
    total = 0.0
    for nodes in trees:
        idx = 0
        while True:
            is_leaf, fidx, thr, left, right = nodes[idx]
            if is_leaf:
                total += thr
                break
            idx = left if row32[fidx] <= thr else right
    return total * inv_n


def _predict_base_mlp_one(mlp: Any, row_list: list[float]) -> np.ndarray | float:
    cache = getattr(mlp, "_fast_mlp_cache", None)
    if cache is None:
        mean = mlp.mean
        scale = mlp.scale
        w1 = mlp.params["w1"]
        b1 = mlp.params["b1"]
        w2 = mlp.params["w2"]
        b2 = mlp.params["b2"]
        is_cls = mlp.meta["task"] == "classification"
        t_mean = float(mlp.meta["target_mean"])
        t_scale = float(mlp.meta["target_scale"])
        cache = (mean, scale, w1, b1, w2, b2, is_cls, t_mean, t_scale)
        mlp._fast_mlp_cache = cache
    mean, scale, w1, b1, w2, b2, is_cls, t_mean, t_scale = cache
    x_arr = np.asarray(row_list, dtype=np.float64)
    x_norm = np.clip((x_arr - mean) / scale, -10.0, 10.0)
    hidden = np.tanh(x_norm @ w1 + b1)
    logits = hidden @ w2 + b2
    if is_cls:
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        return probs / np.sum(probs)
    val = float(logits[0]) * t_scale + t_mean
    return val if val > 0.0 else 0.0


def _transform_one_list(dataset_key: str, comp: HybridComponent, row: list[float]) -> list[float]:
    if dataset_key == "A":
        return comp.transformer.transform_one_list(row)
    if dataset_key == "B":
        if comp.transform_mode == "scaled":
            return comp.transformer.transform_scaled_list(row)
        if comp.transform_mode == "v15_scaled":
            return comp.transformer.transform_v15_scaled_list(row)
        if comp.transform_mode == "v15_raw":
            return comp.transformer.transform_v15_raw_list(row)
        if comp.transform_mode == "pure_dimless":
            return comp.transformer.transform_pure_dimless_list(row)
        return comp.transformer.transform_raw_list(row)
    if comp.transform_mode == "quad":
        return comp.transformer.transform_quad_list(row)
    if comp.transform_mode == "quad_hi":
        return comp.transformer.transform_quad_hi_list(row)
    if comp.transform_mode == "quad_manifold":
        return comp.transformer.transform_quad_manifold_list(row)
    if comp.transform_mode == "hgb_hi":
        return comp.transformer.transform_hgb_hi_list(row)
    if comp.transform_mode == "hgb_manifold":
        return comp.transformer.transform_hgb_manifold_list(row)
    return comp.transformer.transform_hgb_list(row)


class TaskBRegimeCorrRegressor:
    """Shared sqrt-HGB backbone + unlabeled vibration-feature soft-cluster OOF correction."""

    def __init__(
        self,
        base_hgb: HistGradientBoostingRegressor,
        v15_mean: np.ndarray,
        v15_scale: np.ndarray,
        z_mean: np.ndarray,
        z_scale: np.ndarray,
        centers: np.ndarray,
        temp: float,
        delta_k: np.ndarray,
        clip_value: float = 15.0,
        cluster_col_idx: tuple[int, ...] | None = None,
    ) -> None:
        self.base_hgb = base_hgb
        self.v15_mean = np.asarray(v15_mean, dtype=np.float64)
        self.v15_scale = np.asarray(v15_scale, dtype=np.float64)
        self.z_mean = np.asarray(z_mean, dtype=np.float64)
        self.z_scale = np.asarray(z_scale, dtype=np.float64)
        self.centers = np.asarray(centers, dtype=np.float64)
        self.temp = max(float(temp), 1e-6)
        self.delta_k = np.asarray(delta_k, dtype=np.float64)
        self.clip_value = float(clip_value)
        self.cluster_col_idx = tuple(int(i) for i in cluster_col_idx) if cluster_col_idx is not None else None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_rc_cache", None)
        return state

    def predict(self, x_v15_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_v15_raw, dtype=np.float64)
        base_pred = np.asarray(self.base_hgb.predict(arr), dtype=np.float64)
        col_idx = getattr(self, "cluster_col_idx", None)
        arr_c = arr[:, col_idx] if col_idx is not None else arr
        z_s = np.clip((arr_c - self.v15_mean) / self.v15_scale, -self.clip_value, self.clip_value)
        z = np.clip((z_s - self.z_mean) / self.z_scale, -10.0, 10.0)
        d2 = np.sum((z[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        logits = -d2 / self.temp
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        return base_pred + (probs @ self.delta_k)

    def predict_one_list(self, feats_v15_raw: list[float]) -> float:
        cache = getattr(self, "_fast_rc_cache", None)
        if cache is None:
            compiled = _compile_hgb_trees(self.base_hgb)
            col_idx = getattr(self, "cluster_col_idx", None)
            cache = (
                compiled,
                self.v15_mean.tolist(),
                self.v15_scale.tolist(),
                self.z_mean.tolist(),
                self.z_scale.tolist(),
                [c.tolist() for c in self.centers],
                self.temp,
                self.delta_k.tolist(),
                self.clip_value,
                col_idx,
            )
            self._fast_rc_cache = cache
        compiled, v_m, v_s, z_m, z_s, centers, temp, delta_k, clip_v, col_idx = cache
        if compiled is not None:
            base_val = _predict_hgb_one_compiled(compiled, feats_v15_raw)
        else:
            base_val = float(self.base_hgb.predict(np.asarray([feats_v15_raw], dtype=np.float64))[0])
        c_feats = [feats_v15_raw[i] for i in col_idx] if col_idx is not None else feats_v15_raw
        z_row: list[float] = []
        for x, vm, vs, zm, zs in zip(c_feats, v_m, v_s, z_m, z_s):
            vs_val = (x - vm) / vs
            if vs_val > clip_v:
                vs_val = clip_v
            elif vs_val < -clip_v:
                vs_val = -clip_v
            z_val = (vs_val - zm) / zs
            if z_val > 10.0:
                z_val = 10.0
            elif z_val < -10.0:
                z_val = -10.0
            z_row.append(z_val)
        logits = []
        for center in centers:
            d2 = 0.0
            for zv, cv in zip(z_row, center):
                d = zv - cv
                d2 += d * d
            logits.append(-d2 / temp)
        m_log = max(logits)
        exps = [math.exp(v - m_log) for v in logits]
        s_exp = sum(exps) or 1e-12
        corr = sum((e / s_exp) * dk for e, dk in zip(exps, delta_k))
        return base_val + corr


def _predict_component_one(bundle: HybridBundle, comp: HybridComponent, row: list[float]) -> Any:
    if comp.family == "base_mlp":
        mlp = comp.mlp_override if comp.mlp_override is not None else bundle.base_mlp
        val = _predict_base_mlp_one(mlp, row)
        if comp.y_cap is not None and not comp.is_residual and bundle.dataset_key != "A":
            yc = float(comp.y_cap)
            return yc if float(val) > yc else float(val)
        return val

    feats = _transform_one_list(bundle.dataset_key, comp, row)
    if bundle.dataset_key == "A":
        if comp.family.startswith("hgb") or isinstance(comp.estimator, HistGradientBoostingClassifier):
            compiled_clf = getattr(comp, "_compiled_hgb_clf", _UNSET)
            if compiled_clf is _UNSET:
                compiled_clf = _compile_hgb_clf_trees(comp.estimator, comp.classes)
                comp._compiled_hgb_clf = compiled_clf
            if compiled_clf is not None:
                return _predict_hgb_clf_one_compiled(compiled_clf, feats)
            return _predict_hgb_clf_batch(comp, np.asarray([feats], dtype=np.float64))[0].tolist()
        cache = getattr(comp, "_fast_lr_cache", None)
        if cache is None and comp.coef is not None and comp.intercept is not None and comp.classes is not None:
            cache = ([c.tolist() for c in comp.coef], comp.intercept.tolist(), comp.classes)
            comp._fast_lr_cache = cache
        if cache is None:
            return _predict_logreg_fast(comp, np.asarray([feats], dtype=np.float64))[0]
        coef_rows, intercepts, classes = cache
        if len(classes) == 2:
            crow = coef_rows[0]
            z = sum(c * v for c, v in zip(crow, feats)) + intercepts[0]
            z = 500.0 if z > 500.0 else (-500.0 if z < -500.0 else z)
            p1 = 1.0 / (1.0 + math.exp(-z))
            probs_partial = [1.0 - p1, p1]
        else:
            logits = [sum(c * v for c, v in zip(crow, feats)) + b for crow, b in zip(coef_rows, intercepts)]
            m_log = max(logits)
            exps = [math.exp(v - m_log) for v in logits]
            s_exp = sum(exps)
            probs_partial = [e / s_exp for e in exps]
        if len(classes) == 6 and classes == (0, 1, 2, 3, 4, 5):
            return probs_partial
        full = [0.0] * 6
        for cls_idx, prob in zip(classes, probs_partial):
            full[cls_idx] = prob
        return full

    if comp.coef is not None and comp.intercept is not None:
        cache = getattr(comp, "_fast_ridge_cache", None)
        if cache is None:
            cache = (comp.coef.tolist(), float(comp.intercept))
            comp._fast_ridge_cache = cache
        coef_list, intercept_f = cache
        raw = sum(c * v for c, v in zip(coef_list, feats)) + intercept_f
    elif isinstance(comp.estimator, TaskBRegimeCorrRegressor):
        raw = comp.estimator.predict_one_list(feats)
    elif isinstance(comp.estimator, ExtraTreesRegressor):
        compiled_et = getattr(comp, "_compiled_et", _UNSET)
        if compiled_et is _UNSET:
            compiled_et = _compile_et_trees(comp.estimator)
            comp._compiled_et = compiled_et
        if compiled_et is not None:
            raw = _predict_et_one_compiled(compiled_et, feats)
        else:
            raw = float(comp.estimator.predict(np.asarray([feats], dtype=np.float64))[0])
    else:
        compiled = getattr(comp, "_compiled_hgb", _UNSET)
        if compiled is _UNSET:
            compiled = _compile_hgb_trees(comp.estimator)
            comp._compiled_hgb = compiled
        if compiled is not None:
            raw = _predict_hgb_one_compiled(compiled, feats)
        else:
            raw = float(comp.estimator.predict(np.asarray([feats], dtype=np.float64))[0])

    if comp.target_transform == "log1p" and not comp.is_residual:
        clamped = 0.0 if raw < 0.0 else (12.0 if raw > 12.0 else raw)
        pred = math.expm1(clamped)
    elif comp.target_transform == "sqrt" and not comp.is_residual:
        clamped = raw if raw > 0.0 else 0.0
        pred = clamped * clamped
    else:
        pred = raw
    if comp.is_residual:
        return float(pred)
    val = pred if pred > 0.0 else 0.0
    if comp.y_cap is not None:
        yc = float(comp.y_cap)
        if val > yc:
            val = yc
    return float(val)


def _apply_risk_adjuster_one(
    mu: float,
    convex_preds: list[tuple[float, float]],
    ra: dict[str, Any],
    row_list: list[float],
) -> float:
    if len(convex_preds) >= 2:
        total_cw = sum(w for w, _ in convex_preds)
        if total_cw > 0.0:
            mu_c = sum((w / total_cw) * p for w, p in convex_preds)
            var_c = sum((w / total_cw) * ((p - mu_c) ** 2) for w, p in convex_preds)
            sigma_ens = math.sqrt(var_c) if var_c > 0.0 else 0.0
        else:
            sigma_ens = 0.0
    else:
        sigma_ens = 0.0

    transformer = ra.get("transformer")
    if transformer is not None:
        r_recon, d_regime = transformer.manifold_signals_list(row_list)
    else:
        r_recon, d_regime = 0.0, 0.0

    split_thr = float(ra.get("split_threshold", 180.0))
    high_thr = float(ra.get("high_threshold", 250.0))
    lam_s = float(ra.get("lambda_sigma", 0.0))
    lam_r = float(ra.get("lambda_recon", 0.0))
    delta_max = float(ra.get("delta_max", 12.0))
    lam_hi_s = float(ra.get("lambda_hi_sigma", 0.0))
    delta_hi_max = float(ra.get("delta_hi_max", 20.0))
    d_ood_thr = float(ra.get("d_regime_ood_thr", 4.0))
    ood_slope = float(ra.get("ood_upper_slope", 0.0))
    ood_max_pull = float(ra.get("ood_max_pull", 25.0))
    sigma_hi_thr = float(ra.get("sigma_hi_thr", 0.0))

    if mu < split_thr:
        shift = lam_s * sigma_ens + lam_r * r_recon
        if shift < 0.0:
            shift = 0.0
        elif shift > delta_max:
            shift = delta_max
        val = mu - shift
    else:
        excess = d_regime - d_ood_thr
        if excess <= 0.0 or ood_slope <= 0.0:
            ood_pull = 0.0
        else:
            ood_pull = ood_slope * excess
            if ood_pull > ood_max_pull:
                ood_pull = ood_max_pull
        if mu >= high_thr:
            hi_cap = delta_hi_max if delta_hi_max >= ood_max_pull else ood_max_pull
            if sigma_hi_thr > 0.0:
                hi_sigma_term = (lam_hi_s * sigma_ens) if (sigma_ens > sigma_hi_thr or d_regime > d_ood_thr) else 0.0
            else:
                hi_sigma_term = lam_hi_s * sigma_ens
            hi_shift = hi_sigma_term + ood_pull
            if hi_shift < 0.0:
                hi_shift = 0.0
            elif hi_shift > hi_cap:
                hi_shift = hi_cap
            val = mu - hi_shift
        else:
            val = mu - ood_pull
    return val if val > 0.0 else 0.0


_UNSET = object()


def _apply_post_refiner_one(bundle: HybridBundle, acc: list[float], row_list: list[float]) -> list[float]:
    ref = bundle.post_refiner
    cache = getattr(bundle, "_fast_refiner_cache", None)
    if cache is None or cache[0] is not ref:
        c_a, c_b = int(ref["pair"][0]), int(ref["pair"][1])
        temp = float(ref["temp"])
        coef = np.asarray(ref["coef"], dtype=np.float64)
        intercept = np.asarray(ref["intercept"], dtype=np.float64)
        cache = (
            ref,
            c_a,
            c_b,
            temp,
            coef[c_a].tolist(),
            coef[c_b].tolist(),
            float(intercept[c_a]),
            float(intercept[c_b]),
            ref["transformer"],
        )
        bundle._fast_refiner_cache = cache
    _, c_a, c_b, temp, coef_a, coef_b, b_a, b_b, transformer = cache
    if c_a == c_b or not (0 <= c_a < 6 and 0 <= c_b < 6):
        return acc
    winner = max(range(6), key=acc.__getitem__)
    if winner != c_a and winner != c_b:
        return acc
    feats = transformer.transform_one_list(row_list)
    s_a = sum(c * v for c, v in zip(coef_a, feats)) + b_a
    s_b = sum(c * v for c, v in zip(coef_b, feats)) + b_b
    z_a = temp * s_a
    z_b = temp * s_b
    m = z_a if z_a >= z_b else z_b
    e_a = math.exp(z_a - m)
    e_b = math.exp(z_b - m)
    denom = e_a + e_b
    p_a = e_a / denom
    p_b = e_b / denom
    va = acc[c_a] if acc[c_a] > 0.0 else 0.0
    vb = acc[c_b] if acc[c_b] > 0.0 else 0.0
    mass = va + vb
    acc[c_a] = mass * p_a
    acc[c_b] = mass * p_b
    return acc


def _break_ties_one_list(probs: list[float]) -> list[float]:
    clean = [p if (math.isfinite(p) and p >= 0.0) else 0.0 for p in probs]
    total = sum(clean)
    if total <= 0.0:
        clean = [1.0 / 6.0] * 6
    else:
        clean = [p / total for p in clean]
    winner = max(range(6), key=clean.__getitem__)
    top = clean[winner]
    if sum(1 for p in clean if p == top) > 1:
        for j in range(6):
            if j != winner and clean[j] == top:
                clean[j] = math.nextafter(top, 0.0)
        s = sum(clean)
        clean = [p / s for p in clean]
    return clean


def predict_one(bundle: HybridBundle, inputs: Any) -> dict[str, Any]:
    """100% stateless per-row prediction returning exact SDK payload (pure-Python fast path)."""
    row_list = extract_one_list(bundle.dataset_key, inputs)
    if bundle.dataset_key == "A":
        if not bundle.components:
            acc = list(_predict_base_mlp_one(bundle.base_mlp, row_list))
        else:
            acc = [0.0] * 6
            for comp in bundle.components:
                w = comp.weight
                part = _predict_component_one(bundle, comp, row_list)
                for j in range(6):
                    acc[j] += w * float(part[j])
        if bundle.post_refiner is not None:
            acc = _apply_post_refiner_one(bundle, acc, row_list)
        probs = _break_ties_one_list(acc)
        return {
            "outputs": [
                {"label": label, "score": score}
                for label, score in zip(CLASSES, probs)
            ]
        }

    convex_preds: list[tuple[float, float]] = []
    if not bundle.components:
        val = float(_predict_base_mlp_one(bundle.base_mlp, row_list))
    else:
        need_convex = bundle.risk_adjuster is not None and bundle.dataset_key == "C"
        val = 0.0
        for comp in bundle.components:
            part = float(_predict_component_one(bundle, comp, row_list))
            if need_convex and not comp.is_residual:
                convex_preds.append((float(comp.weight), part))
            val += comp.weight * part
    if not math.isfinite(val) or val < 0.0:
        val = 0.0
    if bundle.y_cap is not None and val > float(bundle.y_cap):
        val = float(bundle.y_cap)
    if bundle.risk_adjuster is not None and bundle.dataset_key == "C":
        val = _apply_risk_adjuster_one(val, convex_preds, bundle.risk_adjuster, row_list)
        if bundle.y_cap is not None and val > float(bundle.y_cap):
            val = float(bundle.y_cap)
    return {"outputs": {"value": val}}


def load_bundle(
    dataset_key: str | None,
    model_dir: str | Path,
    baseline_dir: str | Path | None = None,
) -> HybridBundle:
    """Load a HybridBundle from a model directory (or fallback checkpoint.npz)."""
    target = Path(model_dir).resolve(strict=True)
    if target.is_file():
        checkpoint_path = target
        hybrid_path = target.parent / HYBRID_MODEL_FILENAME
    else:
        checkpoint_path = target / BASE_CHECKPOINT_FILENAME
        hybrid_path = target / HYBRID_MODEL_FILENAME

    if not checkpoint_path.is_file():
        raise ValueError(f"missing {BASE_CHECKPOINT_FILENAME} in {target}")
    raw_bytes = checkpoint_path.read_bytes()

    if dataset_key is None:
        with np.load(checkpoint_path, allow_pickle=False) as arrays:
            meta = json.loads(str(arrays["metadata"]))
            dataset_key = meta.get("profile")
    if dataset_key not in TASKS:
        raise ValueError(f"unsupported dataset_key: {dataset_key!r}")

    base_mlp = load_base_mlp(dataset_key, checkpoint_path, baseline_dir=baseline_dir)

    if target.is_dir() and hybrid_path.is_file():
        with hybrid_path.open("rb") as stream:
            payload = pickle.load(stream)
        if not isinstance(payload, dict) or payload.get("format") != HYBRID_BUNDLE_FORMAT:
            raise ValueError("invalid hybrid_model.pkl format")
        if payload.get("dataset_key") != dataset_key:
            raise ValueError("hybrid_model.pkl dataset_key mismatch")
        components = [HybridComponent.from_payload(item) for item in payload["components"]]
        post_refiner = payload.get("post_refiner")
        if post_refiner is not None:
            post_refiner = dict(post_refiner)
        risk_adjuster = payload.get("risk_adjuster")
        if risk_adjuster is not None:
            risk_adjuster = dict(risk_adjuster)
        y_cap = payload.get("y_cap")
        return HybridBundle(
            dataset_key=dataset_key,
            task=TASKS[dataset_key],
            family=str(payload.get("family", "hybrid")),
            round_index=int(payload.get("round_index", 1)),
            base_mlp=base_mlp,
            components=components,
            base_mlp_bytes=raw_bytes,
            metadata=dict(payload.get("metadata", {})),
            post_refiner=post_refiner,
            risk_adjuster=risk_adjuster,
            y_cap=float(y_cap) if y_cap is not None else None,
        )

    return HybridBundle(
        dataset_key=dataset_key,
        task=TASKS[dataset_key],
        family="base_mlp",
        round_index=0,
        base_mlp=base_mlp,
        components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)],
        base_mlp_bytes=raw_bytes,
        metadata={"format": "contest.cpu-mlp.v1"},
    )


def save_bundle(bundle: HybridBundle, candidate_dir: str | Path) -> list[str]:
    """Deterministically serialize bundle into candidate_dir; return relative checkpoint_paths."""
    out_dir = Path(candidate_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / BASE_CHECKPOINT_FILENAME
    if ckpt_path.exists():
        ckpt_path.unlink()
    if bundle.base_mlp_bytes is not None:
        ckpt_path.write_bytes(bundle.base_mlp_bytes)
    else:
        bundle.base_mlp.save(ckpt_path)

    paths = [BASE_CHECKPOINT_FILENAME]
    if not bundle.is_plain_base_mlp:
        hybrid_path = out_dir / HYBRID_MODEL_FILENAME
        payload = {
            "format": HYBRID_BUNDLE_FORMAT,
            "dataset_key": bundle.dataset_key,
            "task": bundle.task,
            "family": bundle.family,
            "round_index": bundle.round_index,
            "components": [comp.to_payload() for comp in bundle.components],
            "metadata": dict(sorted(bundle.metadata.items())),
        }
        if bundle.post_refiner is not None:
            payload["post_refiner"] = {
                k: v for k, v in bundle.post_refiner.items() if not str(k).startswith("_")
            }
        if bundle.risk_adjuster is not None:
            payload["risk_adjuster"] = {
                k: v for k, v in sorted(bundle.risk_adjuster.items()) if not str(k).startswith("_")
            }
        if bundle.y_cap is not None:
            payload["y_cap"] = float(bundle.y_cap)
        hybrid_path.write_bytes(pickle.dumps(payload, protocol=4))
        paths.append(HYBRID_MODEL_FILENAME)
    return paths


def _is_tree_component(comp: HybridComponent) -> bool:
    return comp.family.startswith("hgb") or comp.family == "et" or isinstance(
        comp.estimator,
        (
            HistGradientBoostingRegressor,
            HistGradientBoostingClassifier,
            ExtraTreesRegressor,
            TaskBRegimeCorrRegressor,
        ),
    )


def _drop_lowest_priority_tree(convex: list[HybridComponent], residuals: list[HybridComponent]) -> bool:
    """Drop one redundant/low-weight HGB tree in-place; prefer stale same-(name, family) duplicates."""
    all_trees: list[tuple[str, int, HybridComponent]] = []
    for idx, c in enumerate(convex):
        if _is_tree_component(c):
            all_trees.append(("convex", idx, c))
    for idx, c in enumerate(residuals):
        if _is_tree_component(c):
            all_trees.append(("residual", idx, c))

    counts: dict[tuple[str, str], int] = {}
    for _, _, c in all_trees:
        key = (c.name, c.family)
        counts[key] = counts.get(key, 0) + 1

    droppable = [
        (kind, idx, c)
        for kind, idx, c in all_trees
        if kind == "residual" or len(convex) > 1
    ]
    if not droppable:
        return False

    dup_droppable = [item for item in droppable if counts[(item[2].name, item[2].family)] > 1]
    pool = dup_droppable if dup_droppable else droppable
    # Drop smallest abs(weight); break ties by dropping later index (older) / convex tail
    victim_kind, victim_idx, _ = min(pool, key=lambda item: (abs(item[2].weight), 0 if item[0] == "convex" else 1, -item[1]))
    if victim_kind == "convex":
        convex.pop(victim_idx)
    else:
        residuals.pop(victim_idx)
    return True


def _strip_transient_caches(obj: Any) -> Any:
    """Return a shallow copy with transient _fast_* attributes removed for canonical hashing."""
    if obj is None or not hasattr(obj, "__dict__"):
        return obj
    if not any(str(k).startswith("_fast_") for k in obj.__dict__):
        return obj
    cloned = copy.copy(obj)
    cloned.__dict__ = {k: v for k, v in obj.__dict__.items() if not str(k).startswith("_fast_")}
    return cloned


def _update_canonical_digest(hasher: Any, obj: Any) -> None:
    """Stream a pure value-based, memo-free canonical representation into a SHA-256 hasher.

    Unlike `pickle.dumps`, this is strictly invariant to Python object-identity memoization
    (e.g., before vs after `pickle.loads(pickle.dumps(...))` or `copy.deepcopy`).
    """
    if obj is None:
        hasher.update(b"N;")
        return
    if isinstance(obj, bool):
        hasher.update(b"B1;" if obj else b"B0;")
        return
    if isinstance(obj, np.generic):
        _update_canonical_digest(hasher, obj.item())
        return
    if isinstance(obj, int):
        hasher.update(f"I{obj};".encode("ascii"))
        return
    if isinstance(obj, float):
        if math.isnan(obj):
            hasher.update(b"Fnan;")
        else:
            val = 0.0 if obj == 0.0 else obj
            hasher.update(b"F")
            hasher.update(struct.pack("<d", val))
        return
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        hasher.update(f"S{len(raw)}:".encode("ascii"))
        hasher.update(raw)
        return
    if isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)
        hasher.update(f"Y{len(raw)}:".encode("ascii"))
        hasher.update(raw)
        return
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        hasher.update(f"A{arr.dtype.str}:{arr.shape}:".encode("ascii"))
        if arr.dtype == object:
            for item in arr.flat:
                _update_canonical_digest(hasher, item)
        else:
            raw = arr.tobytes()
            hasher.update(f"{len(raw)}:".encode("ascii"))
            hasher.update(raw)
        return
    if isinstance(obj, (list, tuple)):
        tag = b"L" if isinstance(obj, list) else b"T"
        hasher.update(tag)
        hasher.update(f"{len(obj)}:".encode("ascii"))
        for item in obj:
            _update_canonical_digest(hasher, item)
        return
    if isinstance(obj, (set, frozenset)):
        tag = b"E" if isinstance(obj, set) else b"Z"
        hasher.update(tag)
        elem_digests = []
        for item in obj:
            sub = hashlib.sha256()
            _update_canonical_digest(sub, item)
            elem_digests.append(sub.digest())
        elem_digests.sort()
        hasher.update(f"{len(elem_digests)}:".encode("ascii"))
        for d in elem_digests:
            hasher.update(d)
        return
    if isinstance(obj, dict):
        items = [
            (str(k), v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if not str(k).startswith("_fast_") and k != "_sklearn_version"
        ]
        hasher.update(f"D{len(items)}:".encode("ascii"))
        for k, v in items:
            _update_canonical_digest(hasher, k)
            _update_canonical_digest(hasher, v)
        return
    if isinstance(obj, HistGradientBoostingRegressor):
        compiled = _compile_hgb_trees(obj)
        if compiled is not None:
            _update_canonical_digest(
                hasher,
                ("hgb_reg_compiled", getattr(obj, "loss", None), getattr(obj, "quantile", None), compiled),
            )
            return
    if isinstance(obj, HistGradientBoostingClassifier):
        compiled_clf = _compile_hgb_clf_trees(obj)
        if compiled_clf is not None:
            _update_canonical_digest(
                hasher,
                ("hgb_clf_compiled", getattr(obj, "loss", None), compiled_clf),
            )
            return
    if hasattr(obj, "__dict__"):
        hasher.update(b"O")
        _update_canonical_digest(hasher, type(obj).__module__)
        _update_canonical_digest(hasher, type(obj).__qualname__)
        items = [
            (str(k), v)
            for k, v in sorted(obj.__dict__.items(), key=lambda kv: str(kv[0]))
            if not str(k).startswith("_fast_") and k != "_sklearn_version"
        ]
        hasher.update(f"{len(items)}:".encode("ascii"))
        for k, v in items:
            _update_canonical_digest(hasher, k)
            _update_canonical_digest(hasher, v)
        return
    if hasattr(obj, "__getstate__"):
        try:
            state = obj.__getstate__()
        except Exception:
            state = None
        if state is not None:
            hasher.update(b"G")
            _update_canonical_digest(hasher, type(obj).__module__)
            _update_canonical_digest(hasher, type(obj).__qualname__)
            _update_canonical_digest(hasher, state)
            return
    hasher.update(b"R")
    _update_canonical_digest(hasher, type(obj).__module__)
    _update_canonical_digest(hasher, type(obj).__qualname__)
    _update_canonical_digest(hasher, pickle.dumps(obj, protocol=4))


def _canonicalize_for_digest(obj: Any) -> Any:
    """Convert estimator/transformer/array objects to a pickle-roundtrip-invariant canonical structure."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return ("ndarray", arr.dtype.str, arr.shape, arr.tobytes())
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(_canonicalize_for_digest(v) for v in obj))
    if isinstance(obj, dict):
        return (
            "dict",
            tuple(
                (str(k), _canonicalize_for_digest(v))
                for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
                if not str(k).startswith("_fast_") and k != "_sklearn_version"
            ),
        )
    if isinstance(obj, HistGradientBoostingRegressor):
        compiled = _compile_hgb_trees(obj)
        if compiled is not None:
            return (
                "hgb_reg_compiled",
                getattr(obj, "loss", None),
                getattr(obj, "quantile", None),
                compiled,
            )
    if isinstance(obj, HistGradientBoostingClassifier):
        compiled_clf = _compile_hgb_clf_trees(obj)
        if compiled_clf is not None:
            return (
                "hgb_clf_compiled",
                getattr(obj, "loss", None),
                compiled_clf,
            )
    if hasattr(obj, "__dict__"):
        items = tuple(
            (str(k), _canonicalize_for_digest(v))
            for k, v in sorted(obj.__dict__.items(), key=lambda kv: str(kv[0]))
            if not str(k).startswith("_fast_") and k != "_sklearn_version"
        )
        return ("obj", type(obj).__module__, type(obj).__qualname__, items)
    if hasattr(obj, "__getstate__"):
        try:
            state = obj.__getstate__()
        except Exception:
            state = None
        if state is not None:
            return ("state", type(obj).__module__, type(obj).__qualname__, _canonicalize_for_digest(state))
    return ("raw", type(obj).__module__, type(obj).__qualname__, pickle.dumps(obj, protocol=4))


def _component_semantic_digest(comp: HybridComponent) -> str:
    """Canonical SHA-256 of a component's prediction semantics (excluding name and weight)."""
    payload = comp.to_payload()
    hasher = hashlib.sha256()
    _update_canonical_digest(
        hasher,
        (
            payload["family"],
            bool(payload["is_residual"]),
            payload["target_transform"],
            payload["transform_mode"],
            float(payload["y_cap"]) if payload["y_cap"] is not None else None,
            payload["classes"],
            payload["coef"],
            payload["intercept"],
            payload["estimator"],
            payload["transformer"],
            payload["mlp_override"],
        ),
    )
    return hasher.hexdigest()


def _base_mlp_canonical_bytes(bundle: HybridBundle) -> bytes:
    if bundle.base_mlp_bytes is not None:
        return bundle.base_mlp_bytes
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_ckpt = Path(tmp_dir) / BASE_CHECKPOINT_FILENAME
        bundle.base_mlp.save(tmp_ckpt)
        return tmp_ckpt.read_bytes()


def _canonical_dict_digest(mapping: dict[str, Any] | None) -> str | None:
    if mapping is None:
        return None
    clean = {k: v for k, v in sorted(mapping.items(), key=lambda kv: str(kv[0])) if not str(k).startswith("_")}
    hasher = hashlib.sha256()
    _update_canonical_digest(hasher, clean)
    return hasher.hexdigest()


def _bundles_semantically_identical(a: HybridBundle, b: HybridBundle) -> bool:
    """Return True iff two HybridBundles represent the exact same prediction function."""
    if a is b:
        return True
    if a.dataset_key != b.dataset_key or a.task != b.task:
        return False
    if (a.y_cap is None) != (b.y_cap is None):
        return False
    if a.y_cap is not None and not math.isclose(float(a.y_cap), float(b.y_cap), rel_tol=0.0, abs_tol=1e-12):
        return False
    if _canonical_dict_digest(a.post_refiner) != _canonical_dict_digest(b.post_refiner):
        return False
    if _canonical_dict_digest(a.risk_adjuster) != _canonical_dict_digest(b.risk_adjuster):
        return False
    if _base_mlp_canonical_bytes(a) != _base_mlp_canonical_bytes(b):
        return False

    def _agg_weights(bundle: HybridBundle) -> dict[tuple[bool, str], float]:
        weights: dict[tuple[bool, str], float] = {}
        for comp in bundle.components:
            key = (bool(comp.is_residual), _component_semantic_digest(comp))
            weights[key] = weights.get(key, 0.0) + float(comp.weight)
        return weights

    wa = _agg_weights(a)
    wb = _agg_weights(b)
    if set(wa.keys()) != set(wb.keys()):
        return False
    return all(math.isclose(wa[k], wb[k], rel_tol=0.0, abs_tol=1e-12) for k in wa)


def _normalize_components(
    components: list[HybridComponent],
    *,
    max_active_trees: int | None = MAX_ACTIVE_TREES,
    merge_identical: bool = True,
) -> list[HybridComponent]:
    """Normalize convex base/hybrid components separately from signed residual boosters.

    When merge_identical=True (default), merges components with identical prediction semantics
    (estimator, transformer, target_transform, transform_mode, y_cap, residual flag) BEFORE
    weight thresholding and tree/component pruning so duplicate copies never inflate tree counts.
    """
    if merge_identical:
        convex_merged: dict[str, tuple[HybridComponent, float]] = {}
        residual_merged: dict[str, tuple[HybridComponent, float]] = {}

        for comp in components:
            w = float(comp.weight)
            new_w = float(getattr(comp, "_new_origin_weight", 0.0))
            if comp.is_residual:
                if w == 0.0:
                    continue
                sig = _component_semantic_digest(comp)
                if sig in residual_merged:
                    existing, best_part = residual_merged[sig]
                    existing.weight = float(existing.weight + w)
                    existing._new_origin_weight = float(getattr(existing, "_new_origin_weight", 0.0) + new_w)
                    if abs(w) > best_part:
                        existing.name = comp.name
                        best_part = abs(w)
                    residual_merged[sig] = (existing, best_part)
                else:
                    cloned = copy.copy(comp)
                    cloned.weight = w
                    cloned._new_origin_weight = new_w
                    residual_merged[sig] = (cloned, abs(w))
                continue

            if w <= 0.0:
                continue
            sig = _component_semantic_digest(comp)
            if sig in convex_merged:
                existing, best_part = convex_merged[sig]
                existing.weight = float(existing.weight + w)
                existing._new_origin_weight = float(getattr(existing, "_new_origin_weight", 0.0) + new_w)
                if w > best_part:
                    existing.name = comp.name
                    best_part = w
                convex_merged[sig] = (existing, best_part)
            else:
                cloned = copy.copy(comp)
                cloned.weight = w
                cloned._new_origin_weight = new_w
                convex_merged[sig] = (cloned, w)

        convex = [c for c, _ in convex_merged.values() if c.weight >= MIN_COMPONENT_WEIGHT]
        residuals = [c for c, _ in residual_merged.values() if abs(c.weight) >= MIN_COMPONENT_WEIGHT]
    else:
        convex = []
        residuals = []
        base_weight = 0.0
        base_new_w = 0.0
        base_caps: list[float | None] = []
        for comp in components:
            if comp.is_residual:
                if abs(comp.weight) >= MIN_COMPONENT_WEIGHT:
                    residuals.append(copy.copy(comp))
                continue
            if comp.weight <= 0.0:
                continue
            if comp.family == "base_mlp" and comp.mlp_override is None:
                base_weight += comp.weight
                base_new_w += float(getattr(comp, "_new_origin_weight", 0.0))
                base_caps.append(comp.y_cap)
            else:
                convex.append(copy.copy(comp))
        if base_weight > 0.0:
            merged_base_cap = (
                max(float(c) for c in base_caps if c is not None)
                if base_caps and all(c is not None for c in base_caps)
                else None
            )
            bc = HybridComponent(name="base_mlp", family="base_mlp", weight=base_weight, y_cap=merged_base_cap)
            bc._new_origin_weight = base_new_w
            convex.append(bc)
        convex = [c for c in convex if c.weight >= MIN_COMPONENT_WEIGHT]
    if not convex:
        convex = [HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)]
    convex.sort(key=lambda c: (-c.weight, c.name))
    # Cap stale non-tree same-(name, family) duplicates at 2 so repeated parent blends cannot crowd MAX_COMPONENTS.
    nontree_seen: dict[tuple[str, str], int] = {}
    dedup_convex: list[HybridComponent] = []
    for c in convex:
        if not _is_tree_component(c) and c.family != "base_mlp":
            k = (c.name, c.family)
            cnt = nontree_seen.get(k, 0)
            if cnt >= 2:
                continue
            nontree_seen[k] = cnt + 1
        dedup_convex.append(c)
    convex = dedup_convex
    residuals.sort(key=lambda c: (-abs(c.weight), c.name))
    residuals = residuals[: min(3, max(0, MAX_COMPONENTS - 1))]
    convex = convex[: max(1, MAX_COMPONENTS - len(residuals))]

    if max_active_trees is not None and max_active_trees > 0:
        while sum(1 for c in (*convex, *residuals) if _is_tree_component(c)) > max_active_trees:
            if not _drop_lowest_priority_tree(convex, residuals):
                break

    total = sum(c.weight for c in convex)
    for comp in convex:
        comp.weight = float(comp.weight / total)
    return [*convex, *residuals]


def _enforce_bundle_size_budget(
    components: list[HybridComponent],
    *,
    max_bytes: int | None = None,
) -> list[HybridComponent]:
    """Ensure serialized hybrid_model.pkl stays within soft byte budget without shrinking below 1 tree."""
    budget_bytes = MAX_BUNDLE_PICKLE_BYTES if max_bytes is None else int(max_bytes)
    convex = [copy.copy(c) for c in components if not c.is_residual]
    residuals = [copy.copy(c) for c in components if c.is_residual]
    while len(pickle.dumps([c.to_payload() for c in (*convex, *residuals)], protocol=4)) > budget_bytes:
        tree_cnt = sum(1 for c in (*convex, *residuals) if _is_tree_component(c))
        if tree_cnt <= 1:
            break
        if not _drop_lowest_priority_tree(convex, residuals):
            break
    if not convex:
        convex = [HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)]
    total = sum(c.weight for c in convex)
    for comp in convex:
        comp.weight = float(comp.weight / total)
    return [*convex, *residuals]


def _contiguous_block_splits(
    n: int,
    max_splits: int = 3,
    min_block_rows: int = 12,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Order-preserving contiguous block CV splits (no shuffle, no meta dependency)."""
    if n < min_block_rows * 2:
        return []
    k = min(int(max_splits), n // int(min_block_rows))
    if k < 2:
        return []
    chunks = np.array_split(np.arange(n, dtype=np.int64), k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for idx_fold in range(k):
        va_idx = chunks[idx_fold]
        tr_idx = np.concatenate([chunks[j] for j in range(k) if j != idx_fold])
        if len(va_idx) and len(tr_idx):
            splits.append((tr_idx, va_idx))
    return splits


def _parent_residual_bundle(
    parent_bundle: HybridBundle,
    residual_comps: list[tuple[HybridComponent, float]],
    *,
    family: str,
    metadata: dict[str, Any] | None = None,
    enable_tree_bloat_guard: bool = True,
) -> HybridBundle:
    """Attach damped residual corrector(s) directly on top of the active parent_bundle."""
    active_residuals = [
        (comp, float(weight))
        for comp, weight in residual_comps
        if abs(float(weight)) >= MIN_COMPONENT_WEIGHT
    ]
    if enable_tree_bloat_guard and active_residuals:
        parent_tree_cnt = sum(1 for c in parent_bundle.components if _is_tree_component(c))
        tree_slots = max(0, MAX_ACTIVE_TREES - parent_tree_cnt)
        non_tree_res = [(c, w) for c, w in active_residuals if not _is_tree_component(c)]
        tree_res = sorted(
            [(c, w) for c, w in active_residuals if _is_tree_component(c)],
            key=lambda item: -abs(item[1]),
        )[:tree_slots]
        active_residuals = [*non_tree_res, *tree_res]
    copied_ra = dict(parent_bundle.risk_adjuster) if parent_bundle.risk_adjuster is not None else None
    copied_pr = copy.copy(parent_bundle.post_refiner) if parent_bundle.post_refiner is not None else None
    if not active_residuals:
        return HybridBundle(
            dataset_key=parent_bundle.dataset_key,
            task=parent_bundle.task,
            family=parent_bundle.family if not parent_bundle.is_plain_base_mlp else family,
            round_index=parent_bundle.round_index,
            base_mlp=parent_bundle.base_mlp,
            base_mlp_bytes=parent_bundle.base_mlp_bytes,
            components=[copy.copy(c) for c in parent_bundle.components],
            metadata=dict(metadata if metadata is not None else parent_bundle.metadata),
            post_refiner=copied_pr,
            risk_adjuster=copied_ra,
            y_cap=parent_bundle.y_cap,
        )

    comps = [copy.copy(c) for c in parent_bundle.components]
    for comp, weight in active_residuals:
        res_copy = copy.copy(comp)
        res_copy.is_residual = True
        res_copy.weight = float(weight)
        comps.append(res_copy)
    max_trees = MAX_ACTIVE_TREES if enable_tree_bloat_guard else None
    norm = _normalize_components(comps, max_active_trees=max_trees)
    if enable_tree_bloat_guard:
        norm = _enforce_bundle_size_budget(norm)
    return HybridBundle(
        dataset_key=parent_bundle.dataset_key,
        task=parent_bundle.task,
        family=family,
        round_index=parent_bundle.round_index,
        base_mlp=parent_bundle.base_mlp,
        base_mlp_bytes=parent_bundle.base_mlp_bytes,
        components=norm,
        metadata=dict(metadata or {}),
        post_refiner=copied_pr,
        risk_adjuster=copied_ra,
        y_cap=parent_bundle.y_cap,
    )


def blend_bundles(
    new_bundle: HybridBundle,
    parent_bundle: HybridBundle,
    alpha: float,
    *,
    candidate_id: str | None = None,
    enable_tree_bloat_guard: bool = True,
) -> HybridBundle:
    """Create a bounded flat convex blend: alpha * new_bundle + (1 - alpha) * parent_bundle."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if new_bundle.dataset_key != parent_bundle.dataset_key:
        raise ValueError("cannot blend bundles from different datasets")
    if alpha == 1.0:
        return new_bundle
    if alpha == 0.0:
        return parent_bundle
    if _bundles_semantically_identical(new_bundle, parent_bundle):
        return parent_bundle

    scaled: list[HybridComponent] = []
    for comp in new_bundle.components:
        c = copy.copy(comp)
        c.weight = comp.weight * alpha
        c._new_origin_weight = abs(float(c.weight))
        scaled.append(c)

    parent_differs = new_bundle.base_mlp_bytes != parent_bundle.base_mlp_bytes
    for comp in parent_bundle.components:
        c = copy.copy(comp)
        c.weight = comp.weight * (1.0 - alpha)
        c._new_origin_weight = 0.0
        if c.family == "base_mlp" and c.mlp_override is None and parent_differs:
            c.mlp_override = _clone_base_mlp(parent_bundle.base_mlp)
        scaled.append(c)

    out_base_mlp = new_bundle.base_mlp
    out_base_mlp_bytes = new_bundle.base_mlp_bytes
    max_trees = MAX_ACTIVE_TREES if enable_tree_bloat_guard else None
    components = _normalize_components(
        scaled, max_active_trees=max_trees, merge_identical=enable_tree_bloat_guard
    )
    if enable_tree_bloat_guard:
        components = _enforce_bundle_size_budget(components)
    new_survived = any(
        float(getattr(c, "_new_origin_weight", 0.0)) >= MIN_COMPONENT_WEIGHT
        for c in components
    )
    for c in components:
        c.__dict__.pop("_new_origin_weight", None)
    if not new_survived:
        return parent_bundle
    has_residual = any(c.is_residual for c in components)
    base_comps = [c for c in components if c.family == "base_mlp"]
    if not has_residual and base_comps and all(c.mlp_override is not None for c in base_comps):
        # If pruning dropped the tiny newly trained base_mlp component, keep the active parent MLP trunk
        # in checkpoint.npz rather than advancing steps on an unused weight tensor.
        primary_base = max(base_comps, key=lambda c: c.weight)
        out_base_mlp = _clone_base_mlp(primary_base.mlp_override)
        primary_base.mlp_override = None
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_ckpt = Path(tmp_dir) / BASE_CHECKPOINT_FILENAME
            out_base_mlp.save(tmp_ckpt)
            out_base_mlp_bytes = tmp_ckpt.read_bytes()

    caps = [yc for yc in (new_bundle.y_cap, parent_bundle.y_cap) if yc is not None]
    out_y_cap = max(caps) if caps else None

    return HybridBundle(
        dataset_key=new_bundle.dataset_key,
        task=new_bundle.task,
        family="ensemble",
        round_index=new_bundle.round_index,
        base_mlp=out_base_mlp,
        base_mlp_bytes=out_base_mlp_bytes,
        components=components,
        metadata={"blend_alpha": round(float(alpha), 4), "candidate_id": candidate_id or "blend"},
        post_refiner=None,
        risk_adjuster=None,
        y_cap=out_y_cap,
    )


def summarize_active_components(bundle: HybridBundle) -> list[dict[str, Any]]:
    """Return a compact, JSON-serializable summary of active inference components."""
    out: list[dict[str, Any]] = []
    for comp in bundle.components:
        mlp_src = comp.mlp_override if comp.mlp_override is not None else (bundle.base_mlp if comp.family == "base_mlp" else None)
        entry: dict[str, Any] = {
            "name": comp.name,
            "family": comp.family,
            "weight": round(float(comp.weight), 4),
        }
        if comp.is_residual:
            entry["residual"] = True
        if mlp_src is not None:
            entry["steps"] = int(mlp_src.meta.get("steps", 0))
            if comp.mlp_override is not None:
                entry["override"] = True
        out.append(entry)
    return out


def _effective_deadline(t_start: float, cpu_budget_s: float, deadline_s: float | None) -> float:
    budget_end = time.monotonic() + max(0.0, float(cpu_budget_s))
    if deadline_s is None:
        return budget_end
    return min(budget_end, float(deadline_s))


def _remaining_race_s(deadline_mono: float) -> float:
    return deadline_mono - time.monotonic()


def _macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    pred = probs.argmax(axis=1)
    scores = []
    for cls in range(6):
        tp = int(np.sum((pred == cls) & (y == cls)))
        denom = int(np.sum(pred == cls) + np.sum(y == cls))
        scores.append(2.0 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def _rmse(preds: np.ndarray, y: np.ndarray) -> float:
    err = preds - y
    return float(np.sqrt(np.mean(err * err)))


def _make_record(
    candidate_id: str,
    family: str,
    params: dict[str, Any],
    bundle: HybridBundle,
    val_preds: np.ndarray,
    train_wall_s: float,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "family": family,
        "params": params,
        "val_preds": val_preds,
        "train_wall_s": round(float(train_wall_s), 4),
        "model_obj": bundle,
    }


def _fit_continued_mlp(
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    lr_mult: float,
    batch_size: int | None = None,
) -> tuple[Any, bytes]:
    mlp = _clone_base_mlp(parent_bundle.base_mlp)
    mlp.meta["learning_rate"] = float(mlp.meta["learning_rate"] * lr_mult)
    if batch_size is not None:
        mlp.meta["batch_size"] = int(batch_size)
    mlp.fit(x_train, y_train, epochs)
    buf = io.BytesIO()
    arrays = {
        **mlp.params,
        **{"adam_first_" + k: v for k, v in mlp.first.items()},
        **{"adam_second_" + k: v for k, v in mlp.second.items()},
        "mean": mlp.mean,
        "scale": mlp.scale,
        "metadata": np.array(json.dumps(mlp.meta, sort_keys=True, separators=(",", ":"), allow_nan=False)),
    }
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            arr_buf = io.BytesIO()
            np.lib.format.write_array(arr_buf, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            archive.writestr(info, arr_buf.getvalue())
    return mlp, buf.getvalue()


def _continued_mlp_bundle(
    dataset_key: str,
    task: str,
    round_index: int,
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int = 1,
    lr_mult: float = 0.25,
    batch_size: int | None = None,
) -> HybridBundle:
    mlp, mlp_bytes = _fit_continued_mlp(
        parent_bundle, x_train, y_train, epochs, lr_mult, batch_size=batch_size
    )
    return HybridBundle(
        dataset_key=dataset_key,
        task=task,
        family="base_mlp",
        round_index=round_index,
        base_mlp=mlp,
        base_mlp_bytes=mlp_bytes,
        components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)],
        metadata={"epochs": epochs, "lr_mult": lr_mult},
    )


def _anchored_bundle(
    *,
    dataset_key: str,
    task: str,
    family: str,
    round_index: int,
    mlp_bundle: HybridBundle,
    convex_comps: list[tuple[HybridComponent, float]] = (),
    base_weight: float = 0.0,
    residual_comps: list[tuple[HybridComponent, float]] = (),
    metadata: dict[str, Any] | None = None,
    y_cap: float | None = None,
    enable_tree_bloat_guard: bool = True,
) -> HybridBundle:
    comps: list[HybridComponent] = []
    if base_weight > 0.0:
        base_comp_cap = y_cap if (y_cap is not None and not residual_comps and dataset_key != "A") else None
        comps.append(HybridComponent(name="base_mlp", family="base_mlp", weight=float(base_weight), y_cap=base_comp_cap))
    for comp, weight in convex_comps:
        c = copy.copy(comp)
        c.weight = float(weight)
        c.is_residual = False
        comps.append(c)
    for comp, weight in residual_comps:
        c = copy.copy(comp)
        c.weight = float(weight)
        c.is_residual = True
        comps.append(c)
    max_trees = MAX_ACTIVE_TREES if enable_tree_bloat_guard else None
    norm_comps = _normalize_components(comps, max_active_trees=max_trees)
    if enable_tree_bloat_guard and sum(1 for c in norm_comps if _is_tree_component(c)) > 2:
        norm_comps = _enforce_bundle_size_budget(norm_comps)
    return HybridBundle(
        dataset_key=dataset_key,
        task=task,
        family=family,
        round_index=round_index,
        base_mlp=mlp_bundle.base_mlp,
        base_mlp_bytes=mlp_bundle.base_mlp_bytes,
        components=norm_comps,
        metadata=dict(metadata or {}),
        y_cap=y_cap,
    )


def _with_post_refiner(
    base_bundle: HybridBundle,
    post_refiner: dict[str, Any],
    *,
    family: str = "ensemble",
    metadata_extra: dict[str, Any] | None = None,
) -> HybridBundle:
    meta = dict(base_bundle.metadata)
    if metadata_extra:
        meta.update(metadata_extra)
    return HybridBundle(
        dataset_key=base_bundle.dataset_key,
        task=base_bundle.task,
        family=family,
        round_index=base_bundle.round_index,
        base_mlp=base_bundle.base_mlp,
        components=[copy.copy(c) for c in base_bundle.components],
        base_mlp_bytes=base_bundle.base_mlp_bytes,
        metadata=meta,
        post_refiner=post_refiner,
    )


def _detect_train_oof_confused_pair(
    x_tr_s: np.ndarray,
    y_train: np.ndarray,
    unique_cls: np.ndarray,
    cls_counts: np.ndarray,
    seed: int,
) -> tuple[int, int] | None:
    """Detect most-confused class pair strictly via StratifiedKFold OOF on training rows."""
    min_cls_cnt = int(cls_counts.min()) if len(cls_counts) else 0
    if len(unique_cls) < 2 or min_cls_cnt < 2:
        return None
    n_splits = min(5, min_cls_cnt)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_onehot = np.zeros((len(y_train), 6), dtype=np.float64)
    y_onehot[np.arange(len(y_train)), y_train] = 1.0
    oof_pred = np.empty(len(y_train), dtype=np.int64)
    present_mask = np.zeros(6, dtype=bool)
    present_mask[unique_cls] = True
    for tr_idx, va_idx in skf.split(x_tr_s, y_train):
        oof_ridge = Ridge(alpha=1.0, random_state=seed)
        oof_ridge.fit(x_tr_s[tr_idx], y_onehot[tr_idx])
        scores = oof_ridge.predict(x_tr_s[va_idx])
        scores[:, ~present_mask] = -np.inf
        oof_pred[va_idx] = np.argmax(scores, axis=1)
    conf = np.zeros((6, 6), dtype=np.int64)
    for yt, yp in zip(y_train.tolist(), oof_pred.tolist()):
        conf[yt, yp] += 1
    best_pair: tuple[int, int] | None = None
    best_err = 0
    for idx_a in range(len(unique_cls)):
        for idx_b in range(idx_a + 1, len(unique_cls)):
            ca = int(unique_cls[idx_a])
            cb = int(unique_cls[idx_b])
            pair_err = int(conf[ca, cb] + conf[cb, ca])
            if pair_err > best_err:
                best_err = pair_err
                best_pair = (ca, cb)
    return best_pair


def _race_task_a(
    round_index: int,
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cpu_budget_s: float,
    seed: int,
    *,
    cfg: dict[str, bool] | None = None,
    shift_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cfg = cfg or DEFAULT_PHASE1_CONFIG
    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []

    mlp_bundles: list[tuple[str, HybridBundle, np.ndarray, float]] = []
    for epochs, lr_mult in ((1, 0.3), (3, 0.3)):
        if mlp_bundles and (time.perf_counter() - t_start) > cpu_budget_s:
            break
        t1 = time.perf_counter()
        cand_bundle = _continued_mlp_bundle(
            "A", "classification", round_index, parent_bundle, x_train, y_train, epochs=epochs, lr_mult=lr_mult
        )
        preds = predict_batch(cand_bundle, x_val)
        wall = time.perf_counter() - t1
        cid = f"a_mlp_e{epochs}"
        records.append(_make_record(cid, "base_mlp", {"epochs": epochs, "lr_mult": lr_mult}, cand_bundle, preds, wall))
        mlp_bundles.append((cid, cand_bundle, preds, _macro_f1(preds, y_val)))

    _, anchor_mlp, _, _ = max(mlp_bundles, key=lambda item: item[3])

    t0 = time.perf_counter()
    transformer = TaskAFeatureTransformer().fit(x_train)
    x_tr_s = transformer.transform(x_train)
    feat_time = time.perf_counter() - t0

    unique_cls, cls_counts = np.unique(y_train, return_counts=True)
    lr_records: list[dict[str, Any]] = []

    if len(unique_cls) >= 2:
        for c_val in (0.1, 0.3, 1.0, 3.0):
            if time.perf_counter() - t_start > cpu_budget_s:
                break
            t1 = time.perf_counter()
            lr = LogisticRegression(
                C=c_val, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed
            )
            lr.fit(x_tr_s, y_train)
            comp = HybridComponent(
                name=f"a_lr_bal_c{c_val}",
                family="logreg",
                weight=0.95,
                estimator=lr,
                transformer=transformer,
                coef=lr.coef_.copy(),
                intercept=lr.intercept_.copy(),
                classes=tuple(int(c) for c in lr.classes_),
            )
            bundle = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="logreg",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(comp, 0.95)],
                base_weight=0.05,
                metadata={"C": c_val, "weighting": "balanced", "base_mlp_weight": 0.05},
            )
            preds = predict_batch(bundle, x_val)
            rec = _make_record(
                f"a_lr_bal_c{c_val}",
                "logreg",
                {"C": c_val, "class_weight": "balanced"},
                bundle,
                preds,
                feat_time + (time.perf_counter() - t1),
            )
            records.append(rec)
            lr_records.append(rec)

        if time.perf_counter() - t_start < cpu_budget_s:
            t1 = time.perf_counter()
            transformer_z = TaskAFeatureTransformer(mode="sensor_z").fit(x_train)
            x_tr_z = transformer_z.transform(x_train)
            lr_z = LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=500, solver="lbfgs", random_state=seed
            )
            lr_z.fit(x_tr_z, y_train)
            comp_z = HybridComponent(
                name="a_lr_sensor_z_c0.5",
                family="logreg",
                weight=0.95,
                estimator=lr_z,
                transformer=transformer_z,
                coef=lr_z.coef_.copy(),
                intercept=lr_z.intercept_.copy(),
                classes=tuple(int(c) for c in lr_z.classes_),
            )
            bundle_z = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="logreg",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(comp_z, 0.95)],
                base_weight=0.05,
                metadata={"C": 0.5, "weighting": "balanced", "mode": "sensor_z", "base_mlp_weight": 0.05},
            )
            preds_z = predict_batch(bundle_z, x_val)
            rec_z = _make_record(
                "a_lr_sensor_z_c0.5",
                "logreg",
                {"C": 0.5, "class_weight": "balanced", "mode": "sensor_z"},
                bundle_z,
                preds_z,
                time.perf_counter() - t1,
            )
            records.append(rec_z)
            lr_records.append(rec_z)

        if len(x_train) >= 50 and (time.perf_counter() - t_start) < cpu_budget_s:
            recency = np.linspace(0.5, 1.5, len(x_train), dtype=np.float64)
            inv_freq = np.zeros(6, dtype=np.float64)
            for cls_id, cnt in zip(unique_cls, cls_counts):
                inv_freq[int(cls_id)] = len(x_train) / (len(unique_cls) * float(cnt))
            w_rec = recency * inv_freq[y_train]
            w_rec /= w_rec.mean()
            for c_val in (0.3, 1.0):
                if time.perf_counter() - t_start > cpu_budget_s:
                    break
                t1 = time.perf_counter()
                lr = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs", random_state=seed)
                lr.fit(x_tr_s, y_train, sample_weight=w_rec)
                comp = HybridComponent(
                    name=f"a_lr_recency_c{c_val}",
                    family="logreg",
                    weight=0.95,
                    estimator=lr,
                    transformer=transformer,
                    coef=lr.coef_.copy(),
                    intercept=lr.intercept_.copy(),
                    classes=tuple(int(c) for c in lr.classes_),
                )
                bundle = _anchored_bundle(
                    dataset_key="A",
                    task="classification",
                    family="logreg",
                    round_index=round_index,
                    mlp_bundle=anchor_mlp,
                    convex_comps=[(comp, 0.95)],
                    base_weight=0.05,
                    metadata={"C": c_val, "weighting": "recency_balanced", "base_mlp_weight": 0.05},
                )
                preds = predict_batch(bundle, x_val)
                rec = _make_record(
                    f"a_lr_recency_c{c_val}",
                    "logreg",
                    {"C": c_val, "weighting": "recency_balanced"},
                    bundle,
                    preds,
                    feat_time + (time.perf_counter() - t1),
                )
                records.append(rec)
                lr_records.append(rec)

        # Unlabeled covariate shift density-ratio weighted LogReg (only when domain_auc >= 0.65 or mean_abs_z >= 0.25)
        if (
            cfg.get("enable_iw_drift", True)
            and shift_info is not None
            and shift_info.get("triggered")
            and shift_info.get("weights") is not None
            and (time.perf_counter() - t_start) < cpu_budget_s
        ):
            t1 = time.perf_counter()
            w_iw_raw = np.asarray(shift_info["weights"], dtype=np.float64)
            inv_freq_iw = np.zeros(6, dtype=np.float64)
            for cls_id, cnt in zip(unique_cls, cls_counts):
                inv_freq_iw[int(cls_id)] = len(x_train) / (len(unique_cls) * float(cnt))
            w_iw_a = w_iw_raw * inv_freq_iw[y_train]
            w_iw_a /= max(float(w_iw_a.mean()), 1e-12)
            lr_iw = LogisticRegression(C=0.5, max_iter=500, solver="lbfgs", random_state=seed)
            lr_iw.fit(x_tr_s, y_train, sample_weight=w_iw_a)
            comp_iw = HybridComponent(
                name="a_lr_iw",
                family="logreg",
                weight=0.95,
                estimator=lr_iw,
                transformer=transformer,
                coef=lr_iw.coef_.copy(),
                intercept=lr_iw.intercept_.copy(),
                classes=tuple(int(c) for c in lr_iw.classes_),
            )
            bundle_iw = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="logreg",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(comp_iw, 0.95)],
                base_weight=0.05,
                metadata={
                    "C": 0.5,
                    "weighting": "density_ratio_iw",
                    "domain_auc": shift_info.get("domain_auc"),
                    "base_mlp_weight": 0.05,
                },
            )
            preds_iw = predict_batch(bundle_iw, x_val)
            rec_iw = _make_record(
                "a_lr_iw",
                "logreg",
                {"C": 0.5, "weighting": "density_ratio_iw", "domain_auc": shift_info.get("domain_auc")},
                bundle_iw,
                preds_iw,
                feat_time + (time.perf_counter() - t1),
            )
            records.append(rec_iw)
            lr_records.append(rec_iw)

    hgb_a_records: list[dict[str, Any]] = []
    if cfg.get("enable_a_hgb", False) and len(unique_cls) >= 2 and len(x_train) >= 30 and (time.perf_counter() - t_start) < cpu_budget_s:
        a_min_leaf = min(20, max(2, len(x_train) // 25))
        t1 = time.perf_counter()
        hgb_log = HistGradientBoostingClassifier(
            max_iter=45,
            max_depth=3,
            learning_rate=0.10,
            min_samples_leaf=a_min_leaf,
            l2_regularization=6.0,
            max_bins=64,
            class_weight="balanced",
            random_state=seed,
        )
        hgb_log.fit(x_tr_s, y_train)
        comp_hl = HybridComponent(
            name="a_hgb_log",
            family="hgb_clf",
            weight=0.95,
            estimator=hgb_log,
            transformer=transformer,
            classes=tuple(int(c) for c in hgb_log.classes_),
        )
        bundle_hl = _anchored_bundle(
            dataset_key="A",
            task="classification",
            family="hgb_clf",
            round_index=round_index,
            mlp_bundle=anchor_mlp,
            convex_comps=[(comp_hl, 0.95)],
            base_weight=0.05,
            metadata={"max_iter": 45, "max_depth": 3, "mode": "signed_log", "base_mlp_weight": 0.05},
        )
        rec_hl = _make_record(
            "a_hgb_log",
            "hgb_clf",
            {"max_iter": 45, "max_depth": 3, "mode": "signed_log"},
            bundle_hl,
            predict_batch(bundle_hl, x_val),
            feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_hl)
        hgb_a_records.append(rec_hl)

        if (time.perf_counter() - t_start) < cpu_budget_s:
            t1 = time.perf_counter()
            transformer_dual = TaskAFeatureTransformer(mode="dual_space").fit(x_train)
            x_tr_dual = transformer_dual.transform(x_train)
            hgb_dual = HistGradientBoostingClassifier(
                max_iter=45,
                max_depth=3,
                learning_rate=0.10,
                min_samples_leaf=a_min_leaf,
                l2_regularization=8.0,
                max_bins=64,
                class_weight="balanced",
                random_state=seed,
            )
            hgb_dual.fit(x_tr_dual, y_train)
            comp_hd = HybridComponent(
                name="a_hgb_dual",
                family="hgb_clf",
                weight=0.95,
                estimator=hgb_dual,
                transformer=transformer_dual,
                classes=tuple(int(c) for c in hgb_dual.classes_),
            )
            bundle_hd = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="hgb_clf",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(comp_hd, 0.95)],
                base_weight=0.05,
                metadata={"max_iter": 45, "max_depth": 3, "mode": "dual_space", "base_mlp_weight": 0.05},
            )
            rec_hd = _make_record(
                "a_hgb_dual",
                "hgb_clf",
                {"max_iter": 45, "max_depth": 3, "mode": "dual_space"},
                bundle_hd,
                predict_batch(bundle_hd, x_val),
                time.perf_counter() - t1,
            )
            records.append(rec_hd)
            hgb_a_records.append(rec_hd)

        if (
            cfg.get("enable_iw_drift", True)
            and shift_info is not None
            and shift_info.get("triggered")
            and shift_info.get("weights") is not None
            and (time.perf_counter() - t_start) < cpu_budget_s
        ):
            t1 = time.perf_counter()
            w_iw_raw = np.asarray(shift_info["weights"], dtype=np.float64)
            inv_freq_h = np.zeros(6, dtype=np.float64)
            for cls_id, cnt in zip(unique_cls, cls_counts):
                inv_freq_h[int(cls_id)] = len(x_train) / (len(unique_cls) * float(cnt))
            w_iw_h = w_iw_raw * inv_freq_h[y_train]
            w_iw_h /= max(float(w_iw_h.mean()), 1e-12)
            hgb_iw = HistGradientBoostingClassifier(
                max_iter=45,
                max_depth=3,
                learning_rate=0.10,
                min_samples_leaf=a_min_leaf,
                l2_regularization=6.0,
                max_bins=64,
                random_state=seed,
            )
            hgb_iw.fit(x_tr_s, y_train, sample_weight=w_iw_h)
            comp_hiw = HybridComponent(
                name="a_hgb_iw",
                family="hgb_clf",
                weight=0.95,
                estimator=hgb_iw,
                transformer=transformer,
                classes=tuple(int(c) for c in hgb_iw.classes_),
            )
            bundle_hiw = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="hgb_clf",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(comp_hiw, 0.95)],
                base_weight=0.05,
                metadata={
                    "max_iter": 45,
                    "max_depth": 3,
                    "weighting": "density_ratio_iw",
                    "domain_auc": shift_info.get("domain_auc"),
                    "base_mlp_weight": 0.05,
                },
            )
            rec_hiw = _make_record(
                "a_hgb_iw",
                "hgb_clf",
                {"max_iter": 45, "max_depth": 3, "weighting": "density_ratio_iw"},
                bundle_hiw,
                predict_batch(bundle_hiw, x_val),
                feat_time + (time.perf_counter() - t1),
            )
            records.append(rec_hiw)
            hgb_a_records.append(rec_hiw)

    best_lr: dict[str, Any] | None = None
    best_hgb: dict[str, Any] | None = None
    ens_hgb_lr_rec: dict[str, Any] | None = None
    rec_z_cand = next((r for r in lr_records if r["candidate_id"] == "a_lr_sensor_z_c0.5"), None)
    if hgb_a_records:
        hgb_a_records.sort(key=lambda r: _macro_f1(r["val_preds"], y_val), reverse=True)
        best_hgb = hgb_a_records[0]
    if lr_records:
        lr_records.sort(key=lambda r: _macro_f1(r["val_preds"], y_val), reverse=True)
        best_lr = lr_records[0]
        if best_hgb is not None:
            hgb_comp = next(c for c in best_hgb["model_obj"].components if c.family == "hgb_clf")
            lr_comp_mix = next(c for c in best_lr["model_obj"].components if c.family == "logreg")
            ens_hl_bundle = _anchored_bundle(
                dataset_key="A",
                task="classification",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=anchor_mlp,
                convex_comps=[(hgb_comp, 0.45), (lr_comp_mix, 0.45)],
                base_weight=0.10,
                metadata={"hgb": best_hgb["candidate_id"], "lr": best_lr["candidate_id"], "base_mlp_weight": 0.10},
            )
            ens_hgb_lr_rec = _make_record(
                "a_ens_hgb_lr",
                "ensemble",
                {"hgb": best_hgb["candidate_id"], "lr": best_lr["candidate_id"]},
                ens_hl_bundle,
                predict_batch(ens_hl_bundle, x_val),
                0.001,
            )
            records.append(ens_hgb_lr_rec)
        if rec_z_cand is not None and best_lr["candidate_id"] != rec_z_cand["candidate_id"]:
            ens_sz = blend_bundles(
                rec_z_cand["model_obj"], best_lr["model_obj"], 0.30, candidate_id="a_ens_log_sensorz_30"
            )
            records.append(
                _make_record(
                    "a_ens_log_sensorz_30",
                    "ensemble",
                    {"base": best_lr["candidate_id"], "sensor_z": "a_lr_sensor_z_c0.5", "alpha": 0.30},
                    ens_sz,
                    predict_batch(ens_sz, x_val),
                    0.001,
                )
            )
        for alpha in (0.7, 0.5):
            cid = f"a_blend_parent_{int(alpha * 100)}"
            blended = blend_bundles(best_lr["model_obj"], parent_bundle, alpha, candidate_id=cid)
            preds = predict_batch(blended, x_val)
            records.append(
                _make_record(
                    cid,
                    "ensemble",
                    {"base": best_lr["candidate_id"], "alpha": alpha, "anchor": "parent"},
                    blended,
                    preds,
                    0.001,
                )
            )
        lr_comp = next(c for c in best_lr["model_obj"].components if c.family == "logreg")
        cid = "a_blend_lr_mlp_70"
        blended_mlp = _anchored_bundle(
            dataset_key="A",
            task="classification",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=anchor_mlp,
            convex_comps=[(lr_comp, 0.7)],
            base_weight=0.3,
            metadata={"base": best_lr["candidate_id"], "alpha": 0.7, "anchor": "continued_mlp"},
        )
        records.append(
            _make_record(
                cid,
                "ensemble",
                {"base": best_lr["candidate_id"], "alpha": 0.7, "anchor": "continued_mlp"},
                blended_mlp,
                predict_batch(blended_mlp, x_val),
                0.001,
            )
        )

    if len(unique_cls) >= 2 and (time.perf_counter() - t_start) < cpu_budget_s:
        t1 = time.perf_counter()
        cls_count_map = {int(c): int(n) for c, n in zip(unique_cls, cls_counts)}
        oof_pair = _detect_train_oof_confused_pair(x_tr_s, y_train, unique_cls, cls_counts, seed)
        has_03 = cls_count_map.get(0, 0) >= 10 and cls_count_map.get(3, 0) >= 10
        primary_pair = oof_pair if oof_pair is not None else ((0, 3) if has_03 else None)

        if primary_pair is not None:
            y_onehot = np.zeros((len(y_train), 6), dtype=np.float64)
            y_onehot[np.arange(len(y_train)), y_train] = 1.0
            ridge_r1 = Ridge(alpha=1.0, random_state=seed).fit(x_tr_s, y_onehot)
            ridge_r5 = Ridge(alpha=5.0, random_state=seed).fit(x_tr_s, y_onehot)
            fit_wall = time.perf_counter() - t1

            def _make_refiner(pair: tuple[int, int], est: Ridge) -> dict[str, Any]:
                return {
                    "pair": (int(pair[0]), int(pair[1])),
                    "temp": 5.0,
                    "coef": np.asarray(est.coef_, dtype=np.float64).copy(),
                    "intercept": np.asarray(est.intercept_, dtype=np.float64).copy(),
                    "transformer": transformer,
                }

            pair_specs: list[tuple[str, tuple[int, int]]] = [("", primary_pair)]
            if has_03 and primary_pair != (0, 3):
                pair_specs.append(("03", (0, 3)))

            for suffix, pair in pair_specs:
                mlp_cid = f"a_mlp_pair{suffix}_r1"
                mlp_ref = _with_post_refiner(
                    anchor_mlp,
                    _make_refiner(pair, ridge_r1),
                    family="ensemble",
                    metadata_extra={"pair": list(pair), "ridge_alpha": 1.0, "temp": 5.0},
                )
                records.append(
                    _make_record(
                        mlp_cid,
                        "ensemble",
                        {"base": "anchor_mlp", "pair": list(pair), "ridge_alpha": 1.0, "temp": 5.0},
                        mlp_ref,
                        predict_batch(mlp_ref, x_val),
                        fit_wall,
                    )
                )
                if best_lr is not None:
                    for r_tag, est, r_alpha in (("r1", ridge_r1, 1.0), ("r5", ridge_r5, 5.0)):
                        lr_cid = f"a_lr_pair{suffix}_{r_tag}"
                        lr_ref = _with_post_refiner(
                            best_lr["model_obj"],
                            _make_refiner(pair, est),
                            family="ensemble",
                            metadata_extra={
                                "base": best_lr["candidate_id"],
                                "pair": list(pair),
                                "ridge_alpha": r_alpha,
                                "temp": 5.0,
                            },
                        )
                        records.append(
                            _make_record(
                                lr_cid,
                                "ensemble",
                                {"base": best_lr["candidate_id"], "pair": list(pair), "ridge_alpha": r_alpha, "temp": 5.0},
                                lr_ref,
                                predict_batch(lr_ref, x_val),
                                fit_wall,
                            )
                        )
                if best_hgb is not None:
                    hgb_cid = f"a_hgb_pair{suffix}_r1"
                    hgb_ref = _with_post_refiner(
                        best_hgb["model_obj"],
                        _make_refiner(pair, ridge_r1),
                        family="ensemble",
                        metadata_extra={
                            "base": best_hgb["candidate_id"],
                            "pair": list(pair),
                            "ridge_alpha": 1.0,
                            "temp": 5.0,
                        },
                    )
                    records.append(
                        _make_record(
                            hgb_cid,
                            "ensemble",
                            {"base": best_hgb["candidate_id"], "pair": list(pair), "ridge_alpha": 1.0, "temp": 5.0},
                            hgb_ref,
                            predict_batch(hgb_ref, x_val),
                            fit_wall,
                        )
                    )
                if ens_hgb_lr_rec is not None:
                    hl_cid = f"a_hgb_lr_pair{suffix}_r1"
                    hl_ref = _with_post_refiner(
                        ens_hgb_lr_rec["model_obj"],
                        _make_refiner(pair, ridge_r1),
                        family="ensemble",
                        metadata_extra={
                            "base": "a_ens_hgb_lr",
                            "pair": list(pair),
                            "ridge_alpha": 1.0,
                            "temp": 5.0,
                        },
                    )
                    records.append(
                        _make_record(
                            hl_cid,
                            "ensemble",
                            {"base": "a_ens_hgb_lr", "pair": list(pair), "ridge_alpha": 1.0, "temp": 5.0},
                            hl_ref,
                            predict_batch(hl_ref, x_val),
                            fit_wall,
                        )
                    )
    return records


def _optimize_b_simplex_ensemble(
    round_index: int,
    parent_bundle: HybridBundle,
    mlp_bundle: HybridBundle,
    candidate_recs: list[dict[str, Any]],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    b_sample_weights: dict[str, np.ndarray | None] | None = None,
    precomputed_oof: dict[str, np.ndarray] | None = None,
    guard_trees: bool = True,
    seed: int = 42,
    deadline_mono: float | None = None,
) -> dict[str, Any] | None:
    """Optimize non-negative simplex weights for Task B via contiguous-block training OOF (zero y_val)."""
    if len(x_train) < 30 or not candidate_recs:
        return None
    comps: list[HybridComponent] = []
    tree_cnt = 0
    seen_names: set[str] = set()
    for rec in candidate_recs:
        comp = next((c for c in rec["model_obj"].components if c.family != "base_mlp" and not c.is_residual), None)
        if comp is None or comp.name in seen_names:
            continue
        if _is_tree_component(comp):
            if tree_cnt >= MAX_ACTIVE_TREES:
                continue
            tree_cnt += 1
        seen_names.add(comp.name)
        comps.append(comp)
        if len(comps) >= 5:
            break
    if len(comps) < 2:
        return None

    m = len(comps) + 1
    w0 = np.full(m, 0.85 / (m - 1), dtype=np.float64)
    w0[-1] = 0.15

    splits = _contiguous_block_splits(len(x_train), max_splits=3, min_block_rows=15)
    oof_req_s = 1.8 if len(x_train) > 2000 else 0.35
    can_oof = bool(splits) and (deadline_mono is None or _remaining_race_s(deadline_mono) >= oof_req_s)

    if can_oof:
        n_tr = len(x_train)
        oof_mlp = np.zeros(n_tr, dtype=np.float64)
        pre_map = precomputed_oof or {}
        oof_by_name = {
            c.name: (pre_map[c.name].copy() if c.name in pre_map else np.zeros(n_tr, dtype=np.float64))
            for c in comps
        }
        comps_to_fit = [c for c in comps if c.name not in pre_map]
        needed_modes = {c.transform_mode for c in comps_to_fit}
        sw_map = b_sample_weights or {}

        for tr_idx, va_idx in splits:
            fold_mlp, _ = _fit_continued_mlp(
                parent_bundle, x_train[tr_idx], y_train[tr_idx], epochs=1, lr_mult=0.3
            )
            oof_mlp[va_idx] = fold_mlp.predict(x_train[va_idx])
            if not comps_to_fit:
                continue

            fold_tf = TaskBFeatureTransformer().fit(x_train[tr_idx])
            tr_feats: dict[str, np.ndarray] = {}
            va_feats: dict[str, np.ndarray] = {}
            for mode in needed_modes:
                if mode == "v15_raw":
                    tr_feats[mode] = fold_tf.transform_v15_raw(x_train[tr_idx])
                    va_feats[mode] = fold_tf.transform_v15_raw(x_train[va_idx])
                elif mode == "v15_scaled":
                    tr_feats[mode] = fold_tf.transform_v15_scaled(x_train[tr_idx])
                    va_feats[mode] = fold_tf.transform_v15_scaled(x_train[va_idx])
                elif mode == "pure_dimless":
                    tr_feats[mode] = fold_tf.transform_pure_dimless(x_train[tr_idx])
                    va_feats[mode] = fold_tf.transform_pure_dimless(x_train[va_idx])
                elif mode == "scaled":
                    tr_feats[mode] = fold_tf.transform_scaled(x_train[tr_idx])
                    va_feats[mode] = fold_tf.transform_scaled(x_train[va_idx])
                else:
                    tr_feats[mode] = fold_tf.transform_raw(x_train[tr_idx])
                    va_feats[mode] = fold_tf.transform_raw(x_train[va_idx])

            y_f_pos = np.maximum(0.0, y_train[tr_idx])
            y_f_sqrt = np.sqrt(y_f_pos)
            y_f_log = np.log1p(y_f_pos)
            f_min_leaf = min(25, max(2, len(tr_idx) // 5))

            for c in comps_to_fit:
                t_mode = c.transform_mode
                if c.family == "ridge":
                    r_f = Ridge(alpha=100.0, random_state=seed)
                    r_f.fit(tr_feats[t_mode], y_f_sqrt)
                    raw_r = r_f.predict(va_feats[t_mode])
                    oof_by_name[c.name][va_idx] = np.maximum(0.0, raw_r) ** 2
                else:
                    est_orig = c.estimator
                    max_it = min(50 if len(x_train) > 2000 else 65, int(getattr(est_orig, "max_iter", 140)))
                    max_d = int(getattr(est_orig, "max_depth", 4))
                    l2_reg = float(getattr(est_orig, "l2_regularization", 5.0))
                    sw_full = sw_map.get(c.name)
                    sw_tr = sw_full[tr_idx] if sw_full is not None else None
                    y_tgt = y_f_log if c.target_transform == "log1p" else y_f_sqrt
                    h_f = HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=max_it,
                        max_depth=max_d,
                        learning_rate=0.09,
                        min_samples_leaf=f_min_leaf,
                        l2_regularization=l2_reg,
                        max_bins=128 if len(x_train) > 2000 else 255,
                        random_state=seed,
                    )
                    h_f.fit(tr_feats[t_mode], y_tgt, sample_weight=sw_tr)
                    raw_h = h_f.predict(va_feats[t_mode])
                    if c.target_transform == "log1p":
                        oof_by_name[c.name][va_idx] = np.expm1(np.clip(raw_h, 0.0, 12.0))
                    else:
                        oof_by_name[c.name][va_idx] = np.maximum(0.0, raw_h) ** 2

        p_mat = np.column_stack([oof_by_name[c.name] for c in comps] + [oof_mlp])
        y_arr = np.asarray(y_train, dtype=np.float64)
        pg_keys = build_pseudo_group_keys("B", x_train, y_arr, seed=seed)
        pg_masks: list[np.ndarray] = []
        if pg_keys is not None:
            for gname in sorted(set(pg_keys)):
                mask = np.array([k == gname for k in pg_keys], dtype=bool)
                if int(np.sum(mask)) >= 10:
                    pg_masks.append(mask)

        def _obj(w: np.ndarray) -> float:
            pred = p_mat @ w
            err = pred - y_arr
            rmse_val = float(np.sqrt(np.mean(err * err)))
            worst_pg = rmse_val
            if pg_masks:
                worst_pg = max(float(np.sqrt(np.mean(err[msk] * err[msk]))) for msk in pg_masks)
            reg = 0.05 * float(np.sum((w - w0) ** 2))
            return rmse_val + 0.25 * worst_pg + reg

        bounds = [(0.0, 0.35 if c.family == "ridge" else 1.0) for c in comps] + [(0.05, 0.35)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = minimize(
                _obj,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}),
                options={"maxiter": 35, "ftol": 1e-6},
            )
        w_opt = np.asarray(res.x if res.success and np.isfinite(res.x).all() else w0, dtype=np.float64)
        w_opt = np.maximum(0.0, w_opt)
        if float(w_opt.sum()) <= 0.0:
            w_opt = w0.copy()
        else:
            w_opt /= float(w_opt.sum())
    else:
        w_opt = w0.copy()

    base_w = max(0.05, float(w_opt[-1]))
    comp_ws = [float(w) for w in w_opt[:-1]]
    paired = [(c, w) for c, w in zip(comps, comp_ws, strict=True) if w >= MIN_COMPONENT_WEIGHT]
    if not paired:
        best_i = int(np.argmax(comp_ws))
        paired = [(comps[best_i], max(MIN_COMPONENT_WEIGHT, comp_ws[best_i]))]
    total_cw = sum(w for _, w in paired) + base_w
    paired = [(c, w / total_cw) for c, w in paired]
    base_w = base_w / total_cw

    ens_bundle = _anchored_bundle(
        dataset_key="B",
        task="regression",
        family="ensemble",
        round_index=round_index,
        mlp_bundle=mlp_bundle,
        convex_comps=paired,
        base_weight=base_w,
        metadata={
            "type": "simplex_opt_oof" if can_oof else "simplex_prior",
            "weights": {**{c.name: round(w, 4) for c, w in paired}, "base_mlp": round(base_w, 4)},
        },
        enable_tree_bloat_guard=guard_trees,
    )
    return _make_record(
        "b_ens_simplex",
        "ensemble",
        {"type": "simplex_opt_oof" if can_oof else "simplex_prior", "components": [c.name for c in ens_bundle.components]},
        ens_bundle,
        predict_batch(ens_bundle, x_val),
        0.005,
    )


def _race_task_b(
    round_index: int,
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cpu_budget_s: float,
    seed: int,
    *,
    deadline_s: float | None = None,
    telemetry: dict[str, Any] | None = None,
    phase1_config: dict[str, Any] | None = None,
    shift_info: dict[str, Any] | None = None,
    drift_regime: str = "STABLE_ACCUMULATION",
) -> list[dict[str, Any]]:
    cfg = _resolve_phase1_config(phase1_config)
    guard_trees = cfg["enable_tree_bloat_guard"]
    t_start = time.perf_counter()
    deadline_mono = _effective_deadline(t_start, cpu_budget_s, deadline_s)
    records: list[dict[str, Any]] = []
    truncated_stages: list[str] = []

    t_mlp = time.perf_counter()
    mlp_bundle = _continued_mlp_bundle(
        "B", "regression", round_index, parent_bundle, x_train, y_train, epochs=1, lr_mult=0.3
    )
    mlp_preds = predict_batch(mlp_bundle, x_val)
    records.append(
        _make_record(
            "b_mlp_e1",
            "base_mlp",
            {"epochs": 1, "lr_mult": 0.3},
            mlp_bundle,
            mlp_preds,
            time.perf_counter() - t_mlp,
        )
    )
    mlp_fit_s = round(time.perf_counter() - t_mlp, 4)

    t0 = time.perf_counter()
    transformer = TaskBFeatureTransformer().fit(x_train)
    x_tr_v15_raw = transformer.transform_v15_raw(x_train)
    x_tr_v15_s = transformer.transform_v15_scaled(x_train)
    v15_feat_time = time.perf_counter() - t0

    # V16 Stage 1 order: run empirically validated dimensionless band-ratio sqrt HGB + Ridge first
    y_train_pos = np.maximum(0.0, y_train)
    y_train_sqrt = np.sqrt(y_train_pos)
    b_min_leaf = min(25, max(2, len(x_train) // 5))
    dimless_records: dict[str, dict[str, Any]] = {}
    first_hybrid_s: float | None = None

    est_b_hgb = 0.42 if len(x_train) > 2000 else 0.05
    if _remaining_race_s(deadline_mono) >= est_b_hgb or not records:
        t1 = time.perf_counter()
        hgb_v15 = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=150,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=b_min_leaf,
            l2_regularization=5.0,
            random_state=seed,
        )
        hgb_v15.fit(x_tr_v15_raw, y_train_sqrt)
        comp_v15 = HybridComponent(
            name="b_dimless_sqrt",
            family="hgb_sqrt",
            weight=0.90,
            estimator=hgb_v15,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="v15_raw",
        )
        bundle_v15 = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_v15, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 150, "max_depth": 4, "target_transform": "sqrt", "transform_mode": "v15_raw", "base_mlp_weight": 0.10},
        )
        rec_v15 = _make_record(
            "b_dimless_sqrt",
            "hgb_sqrt",
            {"max_iter": 150, "max_depth": 4, "target_transform": "sqrt", "features": 110},
            bundle_v15,
            predict_batch(bundle_v15, x_val),
            v15_feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_v15)
        dimless_records["b_dimless_sqrt"] = rec_v15
        first_hybrid_s = round(time.perf_counter() - t_start, 4)
    else:
        truncated_stages.append("b_dimless_sqrt")

    if _remaining_race_s(deadline_mono) > 0.05:
        t1 = time.perf_counter()
        ridge_sqrt = Ridge(alpha=100.0, random_state=seed)
        ridge_sqrt.fit(x_tr_v15_s, y_train_sqrt)
        comp_rsqrt = HybridComponent(
            name="b_dimless_ridge_sqrt",
            family="ridge",
            weight=0.90,
            estimator=ridge_sqrt,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="v15_scaled",
            coef=ridge_sqrt.coef_.copy(),
            intercept=float(ridge_sqrt.intercept_),
        )
        bundle_rsqrt = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_rsqrt, 0.90)],
            base_weight=0.10,
            metadata={"alpha": 100.0, "target_transform": "sqrt", "transform_mode": "v15_scaled"},
        )
        rec_rsqrt = _make_record(
            "b_dimless_ridge_sqrt",
            "ridge",
            {"alpha": 100.0, "target_transform": "sqrt", "features": 110},
            bundle_rsqrt,
            predict_batch(bundle_rsqrt, x_val),
            v15_feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_rsqrt)
        dimless_records["b_dimless_ridge_sqrt"] = rec_rsqrt
        if first_hybrid_s is None:
            first_hybrid_s = round(time.perf_counter() - t_start, 4)
    else:
        truncated_stages.append("b_dimless_ridge_sqrt")

    if "b_dimless_sqrt" in dimless_records and "b_dimless_ridge_sqrt" in dimless_records:
        d_sqrt = next(c for c in dimless_records["b_dimless_sqrt"]["model_obj"].components if c.family != "base_mlp")
        d_ridge = next(c for c in dimless_records["b_dimless_ridge_sqrt"]["model_obj"].components if c.family != "base_mlp")
        ens_dimless = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(d_sqrt, 0.65), (d_ridge, 0.15)],
            base_weight=0.20,
            metadata={"weights": [0.65, 0.15, 0.20], "type": "v15_dimless_ens"},
        )
        records.append(
            _make_record(
                "b_dimless_ens",
                "ensemble",
                {"hgb": "b_dimless_sqrt", "ridge": "b_dimless_ridge_sqrt", "weights": [0.65, 0.15, 0.20]},
                ens_dimless,
                predict_batch(ens_dimless, x_val),
                0.001,
            )
        )

    if _remaining_race_s(deadline_mono) >= est_b_hgb:
        t1 = time.perf_counter()
        hgb_v15_log = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=150,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=b_min_leaf,
            l2_regularization=5.0,
            random_state=seed,
        )
        hgb_v15_log.fit(x_tr_v15_raw, np.log1p(y_train_pos))
        comp_v15_log = HybridComponent(
            name="b_dimless_log1p",
            family="hgb_log1p",
            weight=0.90,
            estimator=hgb_v15_log,
            transformer=transformer,
            target_transform="log1p",
            transform_mode="v15_raw",
        )
        bundle_v15_log = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_v15_log, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 150, "max_depth": 4, "target_transform": "log1p", "transform_mode": "v15_raw", "base_mlp_weight": 0.10},
        )
        rec_v15_log = _make_record(
            "b_dimless_log1p",
            "hgb_log1p",
            {"max_iter": 150, "max_depth": 4, "target_transform": "log1p", "features": 110},
            bundle_v15_log,
            predict_batch(bundle_v15_log, x_val),
            v15_feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_v15_log)
        dimless_records["b_dimless_log1p"] = rec_v15_log
    else:
        truncated_stages.append("b_dimless_log1p")

    if _remaining_race_s(deadline_mono) >= est_b_hgb:
        t1 = time.perf_counter()
        w_b_rec = np.linspace(0.4, 2.0, len(x_train), dtype=np.float64)
        w_b_rec /= w_b_rec.mean()
        hgb_v15_rec = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=150,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=b_min_leaf,
            l2_regularization=5.0,
            random_state=seed,
        )
        hgb_v15_rec.fit(x_tr_v15_raw, y_train_sqrt, sample_weight=w_b_rec)
        comp_v15_rec = HybridComponent(
            name="b_dimless_sqrt_recency",
            family="hgb_sqrt",
            weight=0.90,
            estimator=hgb_v15_rec,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="v15_raw",
        )
        bundle_v15_rec = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_v15_rec, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 150, "target_transform": "sqrt", "weighting": "recency"},
        )
        records.append(
            _make_record(
                "b_dimless_sqrt_recency",
                "hgb_sqrt",
                {"max_iter": 150, "target_transform": "sqrt", "weighting": "recency"},
                bundle_v15_rec,
                predict_batch(bundle_v15_rec, x_val),
                v15_feat_time + (time.perf_counter() - t1),
            )
        )

    if _remaining_race_s(deadline_mono) >= est_b_hgb:
        t1 = time.perf_counter()
        hgb_v15_reg = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=120,
            max_depth=4,
            learning_rate=0.06,
            min_samples_leaf=min(60, max(2, len(x_train) // 5)),
            l2_regularization=15.0,
            random_state=seed,
        )
        hgb_v15_reg.fit(x_tr_v15_raw, y_train_sqrt)
        comp_v15_reg = HybridComponent(
            name="b_dimless_sqrt_reg",
            family="hgb_sqrt",
            weight=0.90,
            estimator=hgb_v15_reg,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="v15_raw",
        )
        bundle_v15_reg = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_v15_reg, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 120, "target_transform": "sqrt", "l2": 15.0},
        )
        records.append(
            _make_record(
                "b_dimless_sqrt_reg",
                "hgb_sqrt",
                {"max_iter": 120, "target_transform": "sqrt", "l2": 15.0},
                bundle_v15_reg,
                predict_batch(bundle_v15_reg, x_val),
                v15_feat_time + (time.perf_counter() - t1),
            )
        )

    # Phase 2.1: Pure dimensionless morphological view (52 scale-invariant features) & meta-free pseudo-bearing Group-DRO
    if cfg["enable_b_pure_dimless"] and _remaining_race_s(deadline_mono) >= est_b_hgb:
        t1 = time.perf_counter()
        x_tr_pure = transformer.transform_pure_dimless(x_train)
        hgb_pure = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=140,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=b_min_leaf,
            l2_regularization=6.0,
            random_state=seed,
        )
        hgb_pure.fit(x_tr_pure, y_train_sqrt)
        comp_pure = HybridComponent(
            name="b_pure_dimless_sqrt",
            family="hgb_sqrt",
            weight=0.90,
            estimator=hgb_pure,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="pure_dimless",
        )
        bundle_pure = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_pure, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 140, "max_depth": 4, "target_transform": "sqrt", "transform_mode": "pure_dimless"},
        )
        rec_pure = _make_record(
            "b_pure_dimless_sqrt",
            "hgb_sqrt",
            {"max_iter": 140, "target_transform": "sqrt", "transform_mode": "pure_dimless", "features": 52},
            bundle_pure,
            predict_batch(bundle_pure, x_val),
            v15_feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_pure)
        dimless_records["b_pure_dimless_sqrt"] = rec_pure
    elif cfg["enable_b_pure_dimless"]:
        truncated_stages.append("b_pure_dimless_sqrt")

    if cfg["enable_b_gdro"] and len(x_train) >= 60 and _remaining_race_s(deadline_mono) >= max(0.35, est_b_hgb * 1.8):
        t1 = time.perf_counter()
        k_clusters = min(5, max(2, len(x_train) // 150))
        km = KMeans(n_clusters=k_clusters, n_init=3, max_iter=80, random_state=seed)
        if cfg.get("enable_b_pure_cluster", False):
            x_tr_pure_c = x_tr_v15_s[:, B_PURE_DIMLESS_IN_V15_IDX]
            p_mean = x_tr_pure_c.mean(axis=0)
            p_std = x_tr_pure_c.std(axis=0)
            p_scale = np.where(p_std < 1e-12, 1.0, p_std)
            x_km_in = np.clip((x_tr_pure_c - p_mean) / p_scale, -10.0, 10.0)
        else:
            x_km_in = x_tr_v15_s
        clusters = km.fit_predict(x_km_in)
        cnts = np.bincount(clusters, minlength=k_clusters)
        w_inv = np.sqrt(len(x_train) / (float(k_clusters) * np.maximum(cnts[clusters], 1)))
        w_init = np.clip(w_inv, 0.8, 1.3)
        w_init /= max(float(w_init.mean()), 1e-12)

        # Step 1: Order-preserving contiguous-block OOF cluster RMSEs (no random shuffle, no meta)
        dro_g = np.ones(k_clusters, dtype=np.float64)
        valid_clusters = np.where(cnts >= 3)[0]
        if len(valid_clusters) >= 2:
            valid_mask = np.isin(clusters, valid_clusters)
            valid_idx = np.where(valid_mask)[0]
            valid_labels = clusters[valid_idx]
            oof_blocks = _contiguous_block_splits(len(valid_idx), max_splits=3, min_block_rows=6)
            if oof_blocks:
                oof_sqrt = np.zeros(len(valid_idx), dtype=np.float64)
                for f_tr, f_va in oof_blocks:
                    tr_rows = valid_idx[f_tr]
                    va_rows = valid_idx[f_va]
                    h_oof = HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=35,
                        max_depth=4,
                        learning_rate=0.10,
                        min_samples_leaf=min(25, max(2, len(tr_rows) // 8)),
                        l2_regularization=5.0,
                        random_state=seed,
                    )
                    h_oof.fit(x_tr_v15_raw[tr_rows], y_train_sqrt[tr_rows], sample_weight=w_init[tr_rows])
                    oof_sqrt[f_va] = h_oof.predict(x_tr_v15_raw[va_rows])
                oof_pred = np.maximum(0.0, oof_sqrt) ** 2
                err_oof = oof_pred - y_train_pos[valid_idx]
                g_rmses = []
                for g in valid_clusters.tolist():
                    m_g = valid_labels == g
                    if int(np.sum(m_g)) > 0:
                        g_rmses.append((g, float(np.sqrt(np.mean(err_oof[m_g] ** 2)))))
                if g_rmses:
                    mean_g_rmse = max(1e-6, float(np.mean([val for _, val in g_rmses])))
                    for g, val in g_rmses:
                        dro_g[g] = float(np.clip(math.exp(0.35 * (val / mean_g_rmse - 1.0)), 0.8, 1.4))

        w_gdro = np.clip(w_init * dro_g[clusters], 0.75, 1.5)
        w_gdro /= max(float(w_gdro.mean()), 1e-12)
        hgb_gdro = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=150,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=b_min_leaf,
            l2_regularization=5.0,
            random_state=seed,
        )
        hgb_gdro.fit(x_tr_v15_raw, y_train_sqrt, sample_weight=w_gdro)
        comp_gdro = HybridComponent(
            name="b_dimless_sqrt_gdro",
            family="hgb_sqrt",
            weight=0.90,
            estimator=hgb_gdro,
            transformer=transformer,
            target_transform="sqrt",
            transform_mode="v15_raw",
        )
        bundle_gdro = _anchored_bundle(
            dataset_key="B",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_gdro, 0.90)],
            base_weight=0.10,
            metadata={"max_iter": 150, "target_transform": "sqrt", "weighting": "pseudo_bearing_gdro", "k_clusters": k_clusters},
        )
        rec_gdro = _make_record(
            "b_dimless_sqrt_gdro",
            "hgb_sqrt",
            {"max_iter": 150, "target_transform": "sqrt", "weighting": "pseudo_bearing_gdro", "k_clusters": k_clusters},
            bundle_gdro,
            predict_batch(bundle_gdro, x_val),
            v15_feat_time + (time.perf_counter() - t1),
        )
        records.append(rec_gdro)
        dimless_records["b_dimless_sqrt_gdro"] = rec_gdro
    elif cfg["enable_b_gdro"] and len(x_train) >= 60:
        truncated_stages.append("b_dimless_sqrt_gdro")

    b_precomputed_oof: dict[str, np.ndarray] = {}
    if (
        cfg["enable_b_regime_corr"]
        and "b_dimless_sqrt" in dimless_records
        and len(x_train) >= 60
        and _remaining_race_s(deadline_mono) >= (1.5 if len(x_train) > 2000 else 0.30)
    ):
        rc_splits = _contiguous_block_splits(len(x_train), max_splits=3, min_block_rows=15)
        if rc_splits:
            t1 = time.perf_counter()
            use_pure_rc = bool(cfg.get("enable_b_regime_pure_cluster", False))
            rc_col_idx = B_PURE_DIMLESS_IN_V15_IDX if use_pure_rc else None
            x_rc_src = x_tr_v15_s[:, rc_col_idx] if rc_col_idx is not None else x_tr_v15_s
            z_mean_rc = x_rc_src.mean(axis=0)
            z_std_rc = x_rc_src.std(axis=0)
            z_scale_rc = np.where(z_std_rc < 1e-12, 1.0, z_std_rc)
            z_tr_rc = np.clip((x_rc_src - z_mean_rc) / z_scale_rc, -10.0, 10.0)
            k_rc = 3
            km_rc = KMeans(n_clusters=k_rc, n_init=5, max_iter=100, random_state=seed).fit(z_tr_rc)
            centers_rc = km_rc.cluster_centers_
            d2_tr_rc = np.sum((z_tr_rc[:, None, :] - centers_rc[None, :, :]) ** 2, axis=2)
            temp_rc = float(np.median(np.min(d2_tr_rc, axis=1)) + 1.0)
            logits_rc = -d2_tr_rc / max(temp_rc, 1e-6)
            logits_rc -= np.max(logits_rc, axis=1, keepdims=True)
            p_tr_rc = np.exp(logits_rc)
            p_tr_rc /= np.maximum(np.sum(p_tr_rc, axis=1, keepdims=True), 1e-12)

            oof_rc_sqrt = np.zeros(len(x_train), dtype=np.float64)
            for tr_i, va_i in rc_splits:
                tf_rc = TaskBFeatureTransformer().fit(x_train[tr_i])
                h_rc_f = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=80,
                    max_depth=4,
                    learning_rate=0.09,
                    min_samples_leaf=min(25, max(2, len(tr_i) // 5)),
                    l2_regularization=5.0,
                    random_state=seed,
                )
                h_rc_f.fit(tf_rc.transform_v15_raw(x_train[tr_i]), np.sqrt(np.maximum(0.0, y_train[tr_i])))
                oof_rc_sqrt[va_i] = h_rc_f.predict(tf_rc.transform_v15_raw(x_train[va_i]))

            b_precomputed_oof["b_dimless_sqrt"] = np.maximum(0.0, oof_rc_sqrt) ** 2
            r_rc_oof = y_train_sqrt - oof_rc_sqrt
            delta_k_rc = np.zeros(k_rc, dtype=np.float64)
            m_shrink_rc = 120.0
            gamma_rc = 0.5
            for k_idx in range(k_rc):
                wk = p_tr_rc[:, k_idx]
                eff_n = float(np.sum(wk))
                if eff_n > 0.0:
                    raw_shift = float(np.sum(wk * r_rc_oof)) / (eff_n + m_shrink_rc)
                    delta_k_rc[k_idx] = float(np.clip(gamma_rc * raw_shift, -2.5, 2.5))

            rc_estimator = TaskBRegimeCorrRegressor(
                base_hgb=hgb_v15,
                v15_mean=transformer.v15_mean_[list(rc_col_idx)] if rc_col_idx is not None else transformer.v15_mean_,
                v15_scale=transformer.v15_scale_[list(rc_col_idx)] if rc_col_idx is not None else transformer.v15_scale_,
                z_mean=z_mean_rc,
                z_scale=z_scale_rc,
                centers=centers_rc,
                temp=temp_rc,
                delta_k=delta_k_rc,
                clip_value=transformer.clip_value,
                cluster_col_idx=rc_col_idx,
            )
            comp_rc = HybridComponent(
                name="b_shared_regime_corr",
                family="hgb_sqrt",
                weight=0.90,
                estimator=rc_estimator,
                transformer=transformer,
                target_transform="sqrt",
                transform_mode="v15_raw",
            )
            bundle_rc = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(comp_rc, 0.90)],
                base_weight=0.10,
                metadata={"type": "shared_sqrt+unlabeled_regime_corr", "k_clusters": k_rc, "m_shrink": m_shrink_rc, "gamma": gamma_rc},
            )
            rec_rc = _make_record(
                "b_shared_regime_corr",
                "hgb_sqrt",
                {"type": "shared_sqrt+unlabeled_regime_corr", "k_clusters": k_rc},
                bundle_rc,
                predict_batch(bundle_rc, x_val),
                v15_feat_time + (time.perf_counter() - t1),
            )
            records.append(rec_rc)
            dimless_records["b_shared_regime_corr"] = rec_rc
    elif cfg["enable_b_regime_corr"] and len(x_train) >= 60:
        truncated_stages.append("b_shared_regime_corr")

    # V19 SDK 1.0.5 zero-gray-zone boundary: never fit Task B training weights on x_va.
    # (unlabeled_covariate_shift is restricted to read-only drift diagnostics only.)
    w_iw_b = None

    # Direct damped parent-residual correction: strictly blocked when parent already has residual layers
    # or when caller blocks same-window / small-delta in-sample residual stacking.
    parent_has_residual = any(c.is_residual for c in parent_bundle.components)
    if (
        round_index > 1
        and not parent_bundle.is_plain_base_mlp
        and not parent_has_residual
        and cfg["allow_b_parent_residual"]
        and _remaining_race_s(deadline_mono) > 0.35
    ):
        t1 = time.perf_counter()
        parent_tr_b = predict_batch(parent_bundle, x_train)
        parent_va_b = predict_batch(parent_bundle, x_val)
        r_parent_b = np.clip(y_train - parent_tr_b, -250.0, 250.0)
        ridge_pb = Ridge(alpha=200.0, random_state=seed)
        ridge_pb.fit(x_tr_v15_s, r_parent_b)
        fit_t_pb = v15_feat_time + (time.perf_counter() - t1)
        va_pb_ridge = np.asarray(transformer.transform_v15_scaled(x_val) @ ridge_pb.coef_ + float(ridge_pb.intercept_), dtype=np.float64)
        for gamma in (0.40, 0.20):
            cid = f"b_resid_parent_ridge_g{int(round(gamma * 100))}"
            comp_pb = HybridComponent(
                name=cid,
                family="ridge",
                weight=gamma,
                estimator=ridge_pb,
                transformer=transformer,
                transform_mode="v15_scaled",
                coef=ridge_pb.coef_.copy(),
                intercept=float(ridge_pb.intercept_),
                is_residual=True,
            )
            bundle_pb = _parent_residual_bundle(
                parent_bundle,
                [(comp_pb, gamma)],
                family="residual_ridge",
                metadata={"residual_over": "parent_bundle", "gamma": gamma, "alpha": 200.0},
                enable_tree_bloat_guard=guard_trees,
            )
            records.append(
                _make_record(
                    cid,
                    "residual_ridge",
                    {"residual_over": "parent_bundle", "gamma": gamma},
                    bundle_pb,
                    predict_batch(bundle_pb, x_val),
                    fit_t_pb,
                )
            )
        if _remaining_race_s(deadline_mono) > 0.25:
            t1 = time.perf_counter()
            hgb_pb = HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=60,
                max_depth=3,
                learning_rate=0.06,
                min_samples_leaf=min(40, max(2, len(x_train) // 8)),
                l2_regularization=10.0,
                random_state=seed,
            )
            hgb_pb.fit(x_tr_v15_raw, r_parent_b)
            fit_t_pbh = v15_feat_time + (time.perf_counter() - t1)
            for gamma in (0.40, 0.20):
                cid = f"b_resid_parent_hgb_g{int(round(gamma * 100))}"
                comp_pbh = HybridComponent(
                    name=cid,
                    family="hgb",
                    weight=gamma,
                    estimator=hgb_pb,
                    transformer=transformer,
                    target_transform="identity",
                    transform_mode="v15_raw",
                    is_residual=True,
                )
                bundle_pbh = _parent_residual_bundle(
                    parent_bundle,
                    [(comp_pbh, gamma)],
                    family="residual_hgb",
                    metadata={"residual_over": "parent_bundle", "gamma": gamma, "max_depth": 3},
                    enable_tree_bloat_guard=guard_trees,
                )
                records.append(
                    _make_record(
                        cid,
                        "residual_hgb",
                        {"residual_over": "parent_bundle", "gamma": gamma},
                        bundle_pbh,
                        predict_batch(bundle_pbh, x_val),
                        fit_t_pbh,
                    )
                )

    simplex_min_rem = 0.15 if len(x_train) > 2000 else 0.05
    if cfg["enable_simplex_opt"] and len(dimless_records) >= 2 and _remaining_race_s(deadline_mono) > simplex_min_rem:
        simplex_pool = [
            dimless_records[k]
            for k in (
                "b_dimless_sqrt",
                "b_dimless_sqrt_gdro",
                "b_pure_dimless_sqrt",
                "b_dimless_sqrt_iw",
                "b_dimless_log1p",
                "b_dimless_ridge_sqrt",
            )
            if k in dimless_records
        ]
        b_sw_map: dict[str, np.ndarray | None] = {}
        if "b_dimless_sqrt_gdro" in dimless_records:
            b_sw_map["b_dimless_sqrt_gdro"] = w_gdro
        if "b_dimless_sqrt_iw" in dimless_records:
            b_sw_map["b_dimless_sqrt_iw"] = w_iw_b
        rec_simplex_b = _optimize_b_simplex_ensemble(
            round_index,
            parent_bundle,
            mlp_bundle,
            simplex_pool,
            x_train,
            y_train,
            x_val,
            b_sample_weights=b_sw_map,
            precomputed_oof=b_precomputed_oof,
            guard_trees=guard_trees,
            seed=seed,
            deadline_mono=deadline_mono,
        )
        if rec_simplex_b is not None:
            records.append(rec_simplex_b)

    # Compute 102-dim legacy raw/scaled transforms only when remaining budget allows fallback Ridge/HGB branches
    x_tr_raw: np.ndarray | None = None
    x_tr_s: np.ndarray | None = None
    feat_time = v15_feat_time
    bins = np.clip(np.floor(y_train / 50.0).astype(np.int64), 0, 1000)
    bin_counts = np.bincount(bins)
    w_bin_sqrt = 1.0 / np.sqrt(bin_counts[bins] + 10.0)
    w_bin_sqrt /= w_bin_sqrt.mean()

    ridge_records: dict[str, dict[str, Any]] = {}
    if _remaining_race_s(deadline_mono) > 0.15:
        t0_leg = time.perf_counter()
        x_tr_raw = transformer.transform_raw(x_train)
        x_tr_s = transformer.transform_scaled(x_train)
        feat_time = v15_feat_time + (time.perf_counter() - t0_leg)
        for cid, alpha, weights in (
            ("b_ridge_unw_a100", 100.0, None),
            ("b_ridge_unw_a500", 500.0, None),
            ("b_ridge_binsqrt_a100", 100.0, w_bin_sqrt),
        ):
            if _remaining_race_s(deadline_mono) <= 0.0:
                truncated_stages.append(cid)
                break
            t1 = time.perf_counter()
            ridge = Ridge(alpha=alpha, random_state=seed)
            ridge.fit(x_tr_s, y_train, sample_weight=weights)
            comp = HybridComponent(
                name=cid,
                family="ridge",
                weight=0.90,
                estimator=ridge,
                transformer=transformer,
                transform_mode="scaled",
                coef=ridge.coef_.copy(),
                intercept=float(ridge.intercept_),
            )
            bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(comp, 0.90)],
                base_weight=0.10,
                metadata={"alpha": alpha, "weighting": "bin_sqrt" if weights is not None else "unweighted"},
            )
            rec = _make_record(
                cid, "ridge", {"alpha": alpha}, bundle, predict_batch(bundle, x_val), feat_time + (time.perf_counter() - t1)
            )
            records.append(rec)
            ridge_records[cid] = rec
    else:
        truncated_stages.append("b_legacy_ridge")

    est_leg_hgb = 0.28 if len(x_train) > 2000 else 0.0
    hgb_records: dict[str, dict[str, Any]] = {}
    if x_tr_raw is not None:
        for cid, max_iter, max_depth, lr, l2, loss_fn, use_log in (
            ("b_hgb_log1p_d4", 95, 4, 0.07, 5.0, "squared_error", True),
            ("b_hgb_mse_d4", 95, 4, 0.07, 5.0, "squared_error", False),
            ("b_hgb_mae_d4", 85, 4, 0.07, 0.0, "absolute_error", False),
        ):
            if _remaining_race_s(deadline_mono) <= est_leg_hgb:
                truncated_stages.append(cid)
                break
            t1 = time.perf_counter()
            hgb = HistGradientBoostingRegressor(
                loss=loss_fn,
                max_iter=max_iter,
                max_depth=max_depth,
                learning_rate=lr,
                min_samples_leaf=min(25, max(2, len(x_train) // 5)),
                l2_regularization=l2,
                random_state=seed,
            )
            y_fit = np.log1p(y_train) if use_log else y_train
            hgb.fit(x_tr_raw, y_fit)
            family_name = "hgb_log1p" if use_log else ("hgb_mae" if loss_fn == "absolute_error" else "hgb")
            comp = HybridComponent(
                name=cid,
                family=family_name,
                weight=0.90,
                estimator=hgb,
                transformer=transformer,
                target_transform="log1p" if use_log else "identity",
                transform_mode="raw",
            )
            bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(comp, 0.90)],
                base_weight=0.10,
                metadata={"max_iter": max_iter, "max_depth": max_depth, "loss": loss_fn, "log1p": use_log, "base_mlp_weight": 0.10},
            )
            rec = _make_record(
                cid,
                comp.family,
                {"max_iter": max_iter, "max_depth": max_depth, "loss": loss_fn, "log1p": use_log},
                bundle,
                predict_batch(bundle, x_val),
                feat_time + (time.perf_counter() - t1),
            )
            records.append(rec)
            hgb_records[cid] = rec

    # Residual Ridge & HGB boosters deferred until dimless + primary models complete
    resid_records: list[dict[str, Any]] = []
    if x_tr_raw is not None and x_tr_s is not None and _remaining_race_s(deadline_mono) > 0.15:
        mlp_tr = mlp_bundle.base_mlp.predict(x_train)
        r_train = y_train - mlp_tr
        for cid, alpha, weights in (
            ("b_resid_ridge_a100", 100.0, None),
            ("b_resid_ridge_binsqrt", 100.0, w_bin_sqrt),
        ):
            if _remaining_race_s(deadline_mono) <= 0.0:
                truncated_stages.append(cid)
                break
            t1 = time.perf_counter()
            ridge = Ridge(alpha=alpha, random_state=seed)
            ridge.fit(x_tr_s, r_train, sample_weight=weights)
            comp = HybridComponent(
                name=cid,
                family="ridge",
                weight=1.0,
                estimator=ridge,
                transformer=transformer,
                transform_mode="scaled",
                coef=ridge.coef_.copy(),
                intercept=float(ridge.intercept_),
                is_residual=True,
            )
            bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="residual_ridge",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                base_weight=1.0,
                residual_comps=[(comp, 1.0)],
                metadata={"alpha": alpha, "residual_over": "continued_base_mlp"},
            )
            rec = _make_record(
                cid, "residual_ridge", {"alpha": alpha}, bundle, predict_batch(bundle, x_val), feat_time + (time.perf_counter() - t1)
            )
            records.append(rec)
            resid_records.append(rec)

        for base_cid, loss_fn, l2 in (
            ("b_resid_hgb_mse_d4", "squared_error", 5.0),
            ("b_resid_hgb_mae_d4", "absolute_error", 0.0),
        ):
            if _remaining_race_s(deadline_mono) <= est_leg_hgb:
                truncated_stages.append(base_cid)
                break
            t1 = time.perf_counter()
            hgb_r = HistGradientBoostingRegressor(
                loss=loss_fn,
                max_iter=85,
                max_depth=4,
                learning_rate=0.07,
                min_samples_leaf=min(25, max(2, len(x_train) // 5)),
                l2_regularization=l2,
                random_state=seed,
            )
            hgb_r.fit(x_tr_raw, r_train)
            fit_t = feat_time + (time.perf_counter() - t1)
            for gamma in (1.0, 0.8):
                cid = base_cid if gamma == 1.0 else f"{base_cid}_g80"
                comp = HybridComponent(
                    name=cid,
                    family="hgb",
                    weight=gamma,
                    estimator=hgb_r,
                    transformer=transformer,
                    target_transform="identity",
                    transform_mode="raw",
                    is_residual=True,
                )
                bundle = _anchored_bundle(
                    dataset_key="B",
                    task="regression",
                    family="residual_hgb",
                    round_index=round_index,
                    mlp_bundle=mlp_bundle,
                    base_weight=1.0,
                    residual_comps=[(comp, gamma)],
                    metadata={"loss": loss_fn, "gamma": gamma, "residual_over": "continued_base_mlp"},
                )
                rec = _make_record(
                    cid,
                    "residual_hgb",
                    {"loss": loss_fn, "gamma": gamma},
                    bundle,
                    predict_batch(bundle, x_val),
                    fit_t,
                )
                records.append(rec)
                resid_records.append(rec)
    else:
        truncated_stages.append("b_residuals")

    if hgb_records and ridge_records:
        best_log = hgb_records.get("b_hgb_log1p_d4") or next(iter(hgb_records.values()))
        best_ridge = min(ridge_records.values(), key=lambda r: _rmse(r["val_preds"], y_val))
        h_comp = next(c for c in best_log["model_obj"].components if c.family != "base_mlp")
        r_comp = next(c for c in best_ridge["model_obj"].components if c.family != "base_mlp")
        for cid, w_hgb, w_ridge, w_anc in (
            ("b_ens_log_ridge_mlp", 0.55, 0.25, 0.20),
            ("b_ens_log_ridge_heavy", 0.70, 0.20, 0.10),
        ):
            ens_bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(h_comp, w_hgb), (r_comp, w_ridge)],
                base_weight=w_anc,
                metadata={"weights": [w_hgb, w_ridge, w_anc]},
            )
            records.append(
                _make_record(
                    cid,
                    "ensemble",
                    {"hgb": best_log["candidate_id"], "ridge": best_ridge["candidate_id"]},
                    ens_bundle,
                    predict_batch(ens_bundle, x_val),
                    0.001,
                )
            )
        if "b_hgb_mse_d4" in hgb_records and "b_hgb_mae_d4" in hgb_records:
            h_mae = next(c for c in hgb_records["b_hgb_mae_d4"]["model_obj"].components if c.family != "base_mlp")
            ens_bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(h_comp, 0.35), (h_mae, 0.35), (r_comp, 0.15)],
                base_weight=0.15,
                metadata={"weights": [0.35, 0.35, 0.15, 0.15]},
            )
            records.append(
                _make_record(
                    "b_ens_mae_log_mix",
                    "ensemble",
                    {"type": "log+mae+ridge+mlp"},
                    ens_bundle,
                    predict_batch(ens_bundle, x_val),
                    0.001,
                )
            )
        if "b_hgb_mse_d4" in hgb_records:
            h_mse = next(c for c in hgb_records["b_hgb_mse_d4"]["model_obj"].components if c.family != "base_mlp")
            ens_bundle = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                convex_comps=[(h_comp, 0.45), (h_mse, 0.25), (r_comp, 0.15)],
                base_weight=0.15,
                metadata={"weights": [0.45, 0.25, 0.15, 0.15]},
            )
            records.append(
                _make_record(
                    "b_ens_hgb_mix",
                    "ensemble",
                    {"type": "log+mse+ridge+mlp"},
                    ens_bundle,
                    predict_batch(ens_bundle, x_val),
                    0.001,
                )
            )

    if len(resid_records) >= 2:
        resid_records.sort(key=lambda r: _rmse(r["val_preds"], y_val))
        r1 = resid_records[0]["model_obj"].components[1]
        r2 = resid_records[1]["model_obj"].components[1]
        if r1.name != r2.name:
            ens_res = _anchored_bundle(
                dataset_key="B",
                task="regression",
                family="residual_ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                base_weight=1.0,
                residual_comps=[(r1, 0.6 * r1.weight), (r2, 0.4 * r2.weight)],
                metadata={"type": "continued_mlp+dual_residual"},
            )
            records.append(
                _make_record(
                    "b_ens_resid_mix",
                    "residual_ensemble",
                    {"r1": r1.name, "r2": r2.name},
                    ens_res,
                    predict_batch(ens_res, x_val),
                    0.001,
                )
            )

    non_parent_res = [r for r in records if (r.get("params") or {}).get("residual_over") != "parent_bundle"]
    if non_parent_res:
        best_single = min(non_parent_res, key=lambda r: _rmse(r["val_preds"], y_val))
        for alpha in (0.7, 0.5, 0.3):
            cid = f"b_blend_parent_{int(alpha * 100)}"
            blended = blend_bundles(
                best_single["model_obj"],
                parent_bundle,
                alpha,
                candidate_id=cid,
                enable_tree_bloat_guard=guard_trees,
            )
            records.append(
                _make_record(
                    cid,
                    "ensemble",
                    {"base": best_single["candidate_id"], "alpha": alpha, "anchor": "parent"},
                    blended,
                    predict_batch(blended, x_val),
                    0.001,
                )
            )
    if telemetry is not None:
        telemetry.update(
            mlp_fit_s=mlp_fit_s,
            feat_s=round(feat_time, 4),
            time_to_first_hybrid_s=first_hybrid_s,
            truncated_stages=truncated_stages,
            race_wall_s=round(time.perf_counter() - t_start, 4),
        )
    return records


def _c_nasa_and_low_p95(preds: np.ndarray, y_val: np.ndarray) -> tuple[float, float | None]:
    err = preds - y_val
    try:
        with np.errstate(over="raise", invalid="raise"):
            penalty = np.expm1(np.abs(err) / np.where(err < 0.0, 13.0, 10.0))
            nasa_mean = float((penalty / len(penalty)).sum())
    except FloatingPointError:
        nasa_mean = float("inf")
    low_err = err[y_val < 105.0]
    low_p95 = float(np.quantile(np.maximum(low_err, 0.0), 0.95, method="linear")) if len(low_err) >= 30 else None
    return nasa_mean, low_p95


def _calibrate_c_risk_bundle(
    bundle: HybridBundle,
    mu_oof: np.ndarray,
    convex_oof: list[tuple[float, np.ndarray]],
    r_recon_oof: np.ndarray,
    d_regime_oof: np.ndarray,
    d_ood_thr: float,
    y_train: np.ndarray,
    transformer: TaskCFeatureTransformer,
    x_val: np.ndarray,
    *,
    relax_oof_gate: bool = True,
) -> tuple[HybridBundle, np.ndarray, dict[str, float]] | None:
    """Calibrate piecewise risk_adjuster strictly on training contiguous-block OOF (zero y_val)."""
    if len(convex_oof) < 2 or len(y_train) < 30:
        return None
    total_cw = sum(w for w, _ in convex_oof)
    if total_cw <= 0.0:
        return None
    mu_c = np.zeros(len(y_train), dtype=np.float64)
    for w, p in convex_oof:
        mu_c += (w / total_cw) * p
    var_c = np.zeros(len(y_train), dtype=np.float64)
    for w, p in convex_oof:
        diff = p - mu_c
        var_c += (w / total_cw) * (diff * diff)
    sigma_ens = np.sqrt(np.maximum(0.0, var_c))

    base_rmse = _rmse(mu_oof, y_train)
    base_nasa, base_low_p95 = _c_nasa_and_low_p95(mu_oof, y_train)
    if not math.isfinite(base_nasa):
        return None
    # Short-circuit dormant downward-only calibration when OOF NASA is >95% underestimation (pred < y).
    err_oof = mu_oof - y_train
    with np.errstate(over="ignore", invalid="ignore"):
        pen_oof = np.expm1(np.abs(err_oof) / np.where(err_oof < 0.0, 13.0, 10.0))
    if np.isfinite(pen_oof).all() and base_nasa > 0.0:
        nasa_under_oof = float((np.where(err_oof < 0.0, pen_oof, 0.0) / len(y_train)).sum())
        if nasa_under_oof / base_nasa > 0.95:
            return None
    base_score = base_rmse + 2.5 * math.log1p(max(0.0, base_nasa))

    split_thr = 180.0
    high_thr = 250.0
    ood_slope = 8.0
    ood_max_pull = 25.0
    sigma_hi_thr = float(np.quantile(sigma_ens, 0.85)) if relax_oof_gate else 0.0
    low_mask = mu_oof < split_thr
    high_mask = mu_oof >= high_thr
    ood_pull = np.clip(ood_slope * np.maximum(0.0, d_regime_oof - d_ood_thr), 0.0, ood_max_pull)
    hi_gate_mask = (sigma_ens > sigma_hi_thr) | (d_regime_oof > d_ood_thr) if sigma_hi_thr > 0.0 else None

    rmse_tol = 0.06 if relax_oof_gate else 1e-9
    nasa_ratio_max = 0.95 if relax_oof_gate else 0.98
    score_gain_min = 0.05 if relax_oof_gate else 1e-6

    best: tuple[float, float, float, float, float, float] | None = None
    for lam_s in (0.0, 0.08):
        for lam_r in (0.0, 0.20):
            dmax = 8.0
            shift_low = np.clip(lam_s * sigma_ens + lam_r * r_recon_oof, 0.0, dmax)
            for lam_hi_s in (0.0, 0.20, 0.35, 0.50):
                if lam_s == 0.0 and lam_r == 0.0 and lam_hi_s == 0.0:
                    continue
                for dhi_max in (12.0, 20.0):
                    if lam_hi_s == 0.0 and dhi_max != 12.0:
                        continue
                    hi_sigma_term = (
                        np.where(hi_gate_mask, lam_hi_s * sigma_ens, 0.0)
                        if hi_gate_mask is not None
                        else (lam_hi_s * sigma_ens)
                    )
                    shift_hi = np.clip(hi_sigma_term + ood_pull, 0.0, max(dhi_max, ood_max_pull))
                    cal = np.where(
                        low_mask,
                        np.maximum(0.0, mu_oof - shift_low),
                        np.where(high_mask, np.maximum(0.0, mu_oof - shift_hi), np.maximum(0.0, mu_oof - ood_pull)),
                    )
                    if bundle.y_cap is not None:
                        cal = np.minimum(cal, float(bundle.y_cap))
                    cal_rmse = _rmse(cal, y_train)
                    if cal_rmse > base_rmse + rmse_tol:
                        continue
                    cal_nasa, cal_low_p95 = _c_nasa_and_low_p95(cal, y_train)
                    if not math.isfinite(cal_nasa) or cal_nasa > base_nasa * nasa_ratio_max:
                        continue
                    if base_low_p95 is not None and (cal_low_p95 is None or cal_low_p95 > base_low_p95 + 1e-9):
                        continue
                    cal_score = cal_rmse + 2.5 * math.log1p(max(0.0, cal_nasa))
                    if cal_score < base_score - score_gain_min and (best is None or cal_score < best[0]):
                        best = (cal_score, lam_s, lam_r, dmax, lam_hi_s, dhi_max)

    if best is None:
        return None
    _, lam_s, lam_r, dmax, lam_hi_s, dhi_max = best
    ra = {
        "split_threshold": split_thr,
        "high_threshold": high_thr,
        "lambda_sigma": lam_s,
        "lambda_recon": lam_r,
        "delta_max": dmax,
        "lambda_hi_sigma": lam_hi_s,
        "delta_hi_max": dhi_max,
        "d_regime_ood_thr": round(float(d_ood_thr), 4),
        "ood_upper_slope": ood_slope,
        "ood_max_pull": ood_max_pull,
        "sigma_hi_thr": round(float(sigma_hi_thr), 6),
        "transformer": transformer,
    }
    cal_bundle = HybridBundle(
        dataset_key=bundle.dataset_key,
        task=bundle.task,
        family=bundle.family,
        round_index=bundle.round_index,
        base_mlp=bundle.base_mlp,
        components=[copy.copy(c) for c in bundle.components],
        base_mlp_bytes=bundle.base_mlp_bytes,
        metadata={**bundle.metadata, "risk_calibrated": True, "risk_calibration_source": "train_oof"},
        post_refiner=bundle.post_refiner,
        risk_adjuster=ra,
        y_cap=bundle.y_cap,
    )
    cal_preds = predict_batch(cal_bundle, x_val)
    return cal_bundle, cal_preds, {
        "lambda_sigma": lam_s,
        "lambda_recon": lam_r,
        "lambda_hi_sigma": lam_hi_s,
        "delta_hi_max": dhi_max,
    }


def _compute_c_asym_oof_predictions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    x_tr_hgb_m: np.ndarray | None = None,
    use_manifold: bool = True,
    strict_infold: bool = True,
    is_large_c: bool | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute 2-fold contiguous-block OOF pilot predictions & asymmetric weights for Task C.

    When strict_infold=True, TaskCFeatureTransformer (including healthy-manifold q70
    label subset and regime scalers) is fitted strictly inside each training fold tr_i,
    guaranteeing zero influence from held-out fold labels y_train[va_i].
    """
    n_c = len(x_train)
    asym_splits = _contiguous_block_splits(n_c, max_splits=2, min_block_rows=15)
    if not asym_splits:
        return None
    large_flag = (n_c > 50_000) if is_large_c is None else bool(is_large_c)
    oof_base_asym = np.zeros(n_c, dtype=np.float64)
    n_it_asym_oof = 24 if large_flag else 45
    for tr_i, va_i in asym_splits:
        if strict_infold or x_tr_hgb_m is None:
            fold_tf = TaskCFeatureTransformer(seed=seed).fit(
                x_train[tr_i], y_train[tr_i] if use_manifold else None
            )
            if use_manifold:
                x_ftr = fold_tf.transform_hgb_manifold(x_train[tr_i])
                x_fva = fold_tf.transform_hgb_manifold(x_train[va_i])
            else:
                x_ftr = fold_tf.transform_hgb_hi(x_train[tr_i])
                x_fva = fold_tf.transform_hgb_hi(x_train[va_i])
        else:
            x_ftr = x_tr_hgb_m[tr_i]
            x_fva = x_tr_hgb_m[va_i]
        h_asym_f = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=n_it_asym_oof,
            max_depth=4,
            learning_rate=0.10,
            min_samples_leaf=min(60, max(5, len(tr_i) // 10)),
            l2_regularization=6.0,
            max_bins=64 if large_flag else 255,
            random_state=seed,
        )
        h_asym_f.fit(x_ftr, y_train[tr_i])
        oof_base_asym[va_i] = np.maximum(0.0, h_asym_f.predict(x_fva))
    err_asym = oof_base_asym - y_train
    hi_term = np.where(y_train >= 240.0, 1.4 * np.minimum(1.5, np.maximum(0.0, -err_asym) / 80.0), 0.0)
    lo_term = np.where(y_train < 120.0, 0.8 * np.minimum(1.2, np.maximum(0.0, err_asym) / 50.0), 0.0)
    w_asym_oof = np.clip(1.0 + hi_term + lo_term, 1.0, 3.2)
    return oof_base_asym, w_asym_oof


def _compute_c_oof_predictions(
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    c_bs: int,
    y_cap: float | None,
    use_manifold: bool,
    hgb_specs_map: dict[str, dict[str, Any]],
    prioritized_cids: list[str],
    *,
    cpu_budget_s: float,
    seed: int,
    deadline_mono: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray] | None:
    """Compute order-preserving contiguous-block OOF predictions on training rows (zero y_val)."""
    n_c = len(x_train)
    is_large_c = n_c > 50_000
    max_k = 2 if is_large_c else 3
    splits = _contiguous_block_splits(n_c, max_splits=max_k, min_block_rows=15)
    if not splits:
        return None
    min_req = 3.0 if is_large_c else 0.15
    if _remaining_race_s(deadline_mono) < min_req:
        return None

    oof_mlp = np.zeros(n_c, dtype=np.float64)
    comp_oof_raw: dict[str, np.ndarray] = {}
    r_recon_oof = np.zeros(n_c, dtype=np.float64)
    d_regime_oof = np.zeros(n_c, dtype=np.float64)

    ridge_a100_oof = np.zeros(n_c, dtype=np.float64)
    ridge_man_oof = np.zeros(n_c, dtype=np.float64) if use_manifold else None
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for tr_idx, va_idx in splits:
        if _remaining_race_s(deadline_mono) < (0.8 if is_large_c else 0.05):
            return None
        fold_mlp, _ = _fit_continued_mlp(
            parent_bundle, x_train[tr_idx], y_train[tr_idx], epochs=1, lr_mult=0.2, batch_size=c_bs
        )
        raw_m = fold_mlp.predict(x_train[va_idx])
        p_m = np.where(np.isfinite(raw_m), np.maximum(0.0, raw_m), 0.0)
        if y_cap is not None:
            p_m = np.minimum(p_m, y_cap)
        oof_mlp[va_idx] = p_m

        if use_manifold:
            fold_tf = TaskCFeatureTransformer(seed=seed).fit(x_train[tr_idx], y_train[tr_idx])
            x_ftr_hm, x_ftr_qm = fold_tf.transform_hgb_and_quad_manifold(x_train[tr_idx])
            x_fva_hm, x_fva_qm = fold_tf.transform_hgb_and_quad_manifold(x_train[va_idx])
            r_recon_oof[va_idx] = x_fva_hm[:, 31]
            d_regime_oof[va_idx] = x_fva_hm[:, 34]
            x_ftr_q, x_fva_q = x_ftr_qm[:, :49], x_fva_qm[:, :49]

            r_man_f = Ridge(alpha=100.0, random_state=seed).fit(x_ftr_qm, y_train[tr_idx])
            p_rm = np.maximum(0.0, r_man_f.predict(x_fva_qm))
            if y_cap is not None:
                p_rm = np.minimum(p_rm, y_cap)
            ridge_man_oof[va_idx] = p_rm
        else:
            fold_tf = TaskCFeatureTransformer(seed=seed).fit(x_train[tr_idx])
            x_ftr_hm, x_ftr_q = fold_tf.transform_hgb_and_quad_hi(x_train[tr_idx])
            x_fva_hm, x_fva_q = fold_tf.transform_hgb_and_quad_hi(x_train[va_idx])
            x_ftr_q, x_fva_q = x_ftr_q, x_fva_q

        r_std_f = Ridge(alpha=100.0, random_state=seed).fit(x_ftr_q, y_train[tr_idx])
        p_rs = np.maximum(0.0, r_std_f.predict(x_fva_q))
        if y_cap is not None:
            p_rs = np.minimum(p_rs, y_cap)
        ridge_a100_oof[va_idx] = p_rs
        fold_cache.append((tr_idx, va_idx, x_ftr_hm, x_fva_hm))

    comp_oof_raw["c_ridge_quad_a100"] = ridge_a100_oof
    if ridge_man_oof is not None:
        comp_oof_raw["c_ridge_quad_man"] = ridge_man_oof

    for cid in prioritized_cids:
        spec = hgb_specs_map.get(cid)
        if spec is None:
            continue
        req = 2.2 if is_large_c else 0.12
        if _remaining_race_s(deadline_mono) < req:
            break
        max_it = int(spec["max_iter"])
        n_it_oof = min(18, max_it) if is_large_c else min(65, max_it)
        lr_oof = min(0.14, float(spec["lr"]) * (max_it / max(1, n_it_oof)))
        max_d = int(spec["max_depth"])
        min_l = int(spec["min_samples_leaf"])
        l2_r = float(spec["l2"])
        tmode = str(spec["tmode"])
        loss_fn = str(spec["loss"])
        s_weights = spec["sample_weight"]
        feat_mode = str(spec["feat_mode"])

        arr_oof = np.zeros(n_c, dtype=np.float64)
        for tr_idx, va_idx, x_ftr_hm, x_fva_hm in fold_cache:
            x_h_tr = x_ftr_hm if feat_mode == "hgb_manifold" else x_ftr_hm[:, :28]
            x_h_va = x_fva_hm if feat_mode == "hgb_manifold" else x_fva_hm[:, :28]
            y_tr_f = y_train[tr_idx]
            if tmode == "log1p":
                y_fit = np.log1p(y_tr_f)
            elif tmode == "sqrt":
                y_fit = np.sqrt(np.maximum(0.0, y_tr_f))
            else:
                y_fit = y_tr_f
            kwargs: dict[str, Any] = {
                "loss": loss_fn,
                "max_iter": n_it_oof,
                "max_depth": max_d,
                "learning_rate": lr_oof,
                "min_samples_leaf": min(min_l, max(2, len(tr_idx) // 10)),
                "l2_regularization": l2_r,
                "max_bins": 64 if is_large_c else 255,
                "random_state": seed,
            }
            if loss_fn == "quantile":
                kwargs["quantile"] = 0.42
            h_f = HistGradientBoostingRegressor(**kwargs)
            sw_tr = s_weights[tr_idx] if s_weights is not None else None
            h_f.fit(x_h_tr, y_fit, sample_weight=sw_tr)
            raw_h = h_f.predict(x_h_va)
            if tmode == "log1p":
                pred_h = np.maximum(0.0, np.expm1(np.clip(raw_h, 0.0, 12.0)))
            elif tmode == "sqrt":
                s_raw = np.maximum(0.0, raw_h)
                pred_h = s_raw * s_raw
            else:
                pred_h = np.maximum(0.0, raw_h)
            if y_cap is not None:
                pred_h = np.minimum(pred_h, y_cap)
            arr_oof[va_idx] = pred_h
        comp_oof_raw[cid] = arr_oof

    return oof_mlp, comp_oof_raw, r_recon_oof, d_regime_oof


def _optimize_c_simplex_ensemble(
    round_index: int,
    mlp_bundle: HybridBundle,
    oof_mlp: np.ndarray | None,
    comp_oof_raw: dict[str, np.ndarray] | None,
    candidate_recs: list[dict[str, Any]],
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    y_cap: float | None = None,
    n_regimes: int = 1,
    guard_trees: bool = True,
) -> dict[str, Any] | None:
    """Optimize non-negative simplex weights for Task C via contiguous-block training OOF (zero y_val)."""
    if len(y_train) < 30 or not candidate_recs:
        return None
    oof_map = comp_oof_raw or {}
    comps: list[HybridComponent] = []
    cols: list[np.ndarray] = []
    tree_cnt = 0
    seen_names: set[str] = set()
    for rec in candidate_recs:
        comp = next((c for c in rec["model_obj"].components if c.family != "base_mlp" and not c.is_residual), None)
        if comp is None or comp.name in seen_names:
            continue
        if oof_mlp is not None and comp.name not in oof_map:
            continue
        if _is_tree_component(comp):
            if tree_cnt >= MAX_ACTIVE_TREES:
                continue
            tree_cnt += 1
        seen_names.add(comp.name)
        comps.append(comp)
        if oof_mlp is not None:
            cols.append(np.asarray(oof_map[comp.name], dtype=np.float64))
        if len(comps) >= 5:
            break
    if len(comps) < 2:
        return None

    m = len(comps) + 1
    w0 = np.full(m, 0.85 / (m - 1), dtype=np.float64)
    w0[-1] = 0.15

    used_oof = oof_mlp is not None and len(cols) == len(comps)
    if used_oof:
        cols.append(np.asarray(oof_mlp, dtype=np.float64))
        p_mat = np.column_stack(cols)
        y_arr = np.asarray(y_train, dtype=np.float64)

        def _obj(w: np.ndarray) -> float:
            pred = p_mat @ w
            if y_cap is not None:
                pred = np.minimum(pred, float(y_cap))
            err = pred - y_arr
            rmse_val = float(np.sqrt(np.mean(err * err)))
            denom = np.where(err < 0.0, 13.0, 10.0)
            exps = np.clip(np.abs(err) / denom, 0.0, 40.0)
            nasa_val = float(np.mean(np.expm1(exps)))
            reg = 0.02 * float(np.sum((w - w0) ** 2))
            return rmse_val + 2.5 * math.log1p(max(0.0, nasa_val)) + reg

        bounds = [(0.0, 1.0)] * (m - 1) + [(0.05, 0.35)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = minimize(
                _obj,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}),
                options={"maxiter": 30, "ftol": 1e-6},
            )
        w_opt = np.asarray(res.x if res.success and np.isfinite(res.x).all() else w0, dtype=np.float64)
        w_opt = np.maximum(0.0, w_opt)
        if float(w_opt.sum()) <= 0.0:
            w_opt = w0.copy()
        else:
            w_opt /= float(w_opt.sum())
    else:
        w_opt = w0.copy()

    base_w = max(0.05, float(w_opt[-1]))
    comp_ws = [float(w) for w in w_opt[:-1]]
    paired = [(c, w) for c, w in zip(comps, comp_ws, strict=True) if w >= MIN_COMPONENT_WEIGHT]
    if not paired:
        best_i = int(np.argmax(comp_ws))
        paired = [(comps[best_i], max(MIN_COMPONENT_WEIGHT, comp_ws[best_i]))]
    total_cw = sum(w for _, w in paired) + base_w
    paired = [(c, w / total_cw) for c, w in paired]
    base_w = base_w / total_cw

    ens_bundle = _anchored_bundle(
        dataset_key="C",
        task="regression",
        family="ensemble",
        round_index=round_index,
        mlp_bundle=mlp_bundle,
        convex_comps=paired,
        base_weight=base_w,
        metadata={
            "candidate_id": "c_ens_simplex",
            "type": "simplex_opt_oof" if used_oof else "simplex_prior",
            "n_regimes": n_regimes,
            "weights": {**{c.name: round(w, 4) for c, w in paired}, "base_mlp": round(base_w, 4)},
        },
        y_cap=y_cap,
        enable_tree_bloat_guard=guard_trees,
    )
    return _make_record(
        "c_ens_simplex",
        "ensemble",
        {"type": "simplex_opt_oof" if used_oof else "simplex_prior", "components": [c.name for c in ens_bundle.components]},
        ens_bundle,
        predict_batch(ens_bundle, x_val),
        0.005,
    )


def _race_task_c(
    round_index: int,
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cpu_budget_s: float,
    seed: int,
    *,
    deadline_s: float | None = None,
    telemetry: dict[str, Any] | None = None,
    phase1_config: dict[str, Any] | None = None,
    shift_info: dict[str, Any] | None = None,
    drift_regime: str = "STABLE_ACCUMULATION",
) -> list[dict[str, Any]]:
    cfg = _resolve_phase1_config(phase1_config)
    t_start = time.perf_counter()
    deadline_mono = _effective_deadline(t_start, cpu_budget_s, deadline_s)
    records: list[dict[str, Any]] = []
    truncated_stages: list[str] = []

    y_cap: float | None = (
        min(max(float(np.max(y_train)) * 1.05, 100.0), 650.0)
        if cfg["enable_c_y_cap"]
        else None
    )
    guard_trees = cfg["enable_tree_bloat_guard"]

    base_bs = int(parent_bundle.base_mlp.meta.get("batch_size", 128))
    c_bs = max(base_bs, 1024) if len(x_train) > 20000 else base_bs
    t_mlp = time.perf_counter()
    mlp_bundle = _continued_mlp_bundle(
        "C", "regression", round_index, parent_bundle, x_train, y_train, epochs=1, lr_mult=0.2, batch_size=c_bs
    )
    if y_cap is not None:
        mlp_bundle.y_cap = y_cap
    mlp_va_raw = mlp_bundle.base_mlp.predict(x_val)
    mlp_va_eval = np.where(np.isfinite(mlp_va_raw), np.maximum(0.0, mlp_va_raw), 0.0)
    if y_cap is not None:
        mlp_va_eval = np.minimum(mlp_va_eval, y_cap)
    records.append(
        _make_record(
            "c_mlp_e1",
            "base_mlp",
            {"epochs": 1, "lr_mult": 0.2, "batch_size": c_bs},
            mlp_bundle,
            mlp_va_eval,
            time.perf_counter() - t_mlp,
        )
    )
    mlp_fit_s = round(time.perf_counter() - t_mlp, 4)

    # Single shared normalization pass (28/49 legacy HI + 35/56 implicit state manifold)
    t0 = time.perf_counter()
    if cfg["enable_c_manifold"]:
        transformer = TaskCFeatureTransformer(seed=seed).fit(x_train, y_train)
        x_tr_hgb_m, x_tr_quad_m = transformer.transform_hgb_and_quad_manifold(x_train)
        x_va_hgb_m, x_va_quad_m = transformer.transform_hgb_and_quad_manifold(x_val)
        x_tr_hgb, x_tr_quad = x_tr_hgb_m[:, :28], x_tr_quad_m[:, :49]
        x_va_hgb, x_va_quad = x_va_hgb_m[:, :28], x_va_quad_m[:, :49]
        d_ood_thr = max(3.5, float(np.quantile(x_tr_hgb_m[:, 34], 0.995)))
        r_recon_va = x_va_hgb_m[:, 31]
        d_regime_va = x_va_hgb_m[:, 34]
    else:
        transformer = TaskCFeatureTransformer(seed=seed).fit(x_train)
        x_tr_hgb, x_tr_quad = transformer.transform_hgb_and_quad_hi(x_train)
        x_va_hgb, x_va_quad = transformer.transform_hgb_and_quad_hi(x_val)
        x_tr_hgb_m, x_tr_quad_m = x_tr_hgb, x_tr_quad
        x_va_hgb_m, x_va_quad_m = x_va_hgb, x_va_quad
        d_ood_thr = 4.0
        r_recon_va = np.zeros(len(x_val), dtype=np.float64)
        d_regime_va = np.zeros(len(x_val), dtype=np.float64)
    feat_time = time.perf_counter() - t0

    comp_va_raw: dict[str, np.ndarray] = {}

    def _fast_c_preds_and_convex(bundle: HybridBundle) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
        out = np.zeros(len(x_val), dtype=np.float64)
        convex_parts: list[tuple[float, np.ndarray]] = []
        for comp in bundle.components:
            if comp.family == "base_mlp" and comp.mlp_override is None and bundle.base_mlp is mlp_bundle.base_mlp:
                part = mlp_va_raw
                if comp.y_cap is not None and not comp.is_residual:
                    part = np.minimum(part, float(comp.y_cap))
            elif comp.transformer is transformer and comp.name in comp_va_raw:
                part = comp_va_raw[comp.name]
            else:
                part = _predict_component(bundle, comp, x_val)
            if not comp.is_residual:
                convex_parts.append((float(comp.weight), part))
            out += comp.weight * part
        out = np.where(np.isfinite(out), np.maximum(0.0, out), 0.0)
        if bundle.y_cap is not None:
            out = np.minimum(out, float(bundle.y_cap))
        return out, convex_parts

    def _fast_c_preds(bundle: HybridBundle) -> np.ndarray:
        return _fast_c_preds_and_convex(bundle)[0]

    w_low = np.where(y_train < 105.0, 1.8, 1.0)
    ridge_records: dict[str, dict[str, Any]] = {}
    first_hybrid_s: float | None = None

    # Tier 1: Fast MLP + Ridge hybrids before heavy HGB trees
    ridge_specs: list[tuple[str, float, np.ndarray | None, str, np.ndarray, np.ndarray]] = [
        ("c_ridge_quad_a100", 100.0, None, "quad_hi", x_tr_quad, x_va_quad),
        ("c_ridge_quad_low", 100.0, w_low, "quad_hi", x_tr_quad, x_va_quad),
    ]
    if cfg["enable_c_manifold"]:
        ridge_specs.append(("c_ridge_quad_man", 100.0, None, "quad_manifold", x_tr_quad_m, x_va_quad_m))

    for idx_r, (cid, alpha, weights, t_mode, x_r_tr, x_r_va) in enumerate(ridge_specs):
        if idx_r > 0 and _remaining_race_s(deadline_mono) <= 0.10:
            truncated_stages.append(cid)
            break
        if _remaining_race_s(deadline_mono) <= 0.0:
            truncated_stages.append(cid)
            break
        t1 = time.perf_counter()
        ridge = Ridge(alpha=alpha, random_state=seed)
        ridge.fit(x_r_tr, y_train, sample_weight=weights)
        comp = HybridComponent(
            name=cid,
            family="ridge",
            weight=0.90,
            estimator=ridge,
            transformer=transformer,
            transform_mode=t_mode,
            coef=ridge.coef_.copy(),
            intercept=float(ridge.intercept_),
            y_cap=y_cap,
        )
        raw_r = np.maximum(0.0, x_r_va @ comp.coef + float(comp.intercept))
        if y_cap is not None:
            raw_r = np.minimum(raw_r, y_cap)
        comp_va_raw[cid] = raw_r
        bundle = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp, 0.90)],
            base_weight=0.10,
            metadata={"alpha": alpha, "n_regimes": transformer.n_regimes_, "base_mlp_weight": 0.10},
            y_cap=y_cap,
            enable_tree_bloat_guard=guard_trees,
        )
        rec = _make_record(
            cid,
            "ridge",
            {"alpha": alpha, "n_regimes": transformer.n_regimes_},
            bundle,
            _fast_c_preds(bundle),
            feat_time + (time.perf_counter() - t1),
        )
        records.append(rec)
        ridge_records[cid] = rec
        if first_hybrid_s is None:
            first_hybrid_s = round(time.perf_counter() - t_start, 4)

    # Tier 2 & 3: Prioritize high-ROI dual-tail/manifold/quantile trees first so tight windows
    # always finish core combinations; defer legacy depth-4 c_hgb_mse to last.
    # V20: Decouple recipe tree iterations from cpu_budget_s so crossing 10s/20s thresholds
    # never mutates model recipes; deadline_mono alone decides which stages complete.
    is_large_c = len(x_train) > 50_000
    n_iter = 55 if is_large_c else 100
    n_iter_d5 = 72 if is_large_c else 100
    min_leaf = min(80, max(5, len(x_train) // 10))
    min_leaf_d5 = min(60, max(5, len(x_train) // 10))
    est_hgb_s = 1.1 if is_large_c else 0.15
    man_mode = "hgb_manifold" if cfg["enable_c_manifold"] else "hgb_hi"
    w_dual_tail = np.where(y_train >= 260.0, 2.2, np.where(y_train < 105.0, 1.5, 1.0))

    hgb_specs: list[tuple[str, int, int, float, int, float, str, str, np.ndarray | None, str, bool]] = [
        ("c_hgb_log1p", n_iter, 4, 0.09, min_leaf, 8.0, "log1p", "squared_error", None, "hgb_hi", True),
    ]
    if cfg["enable_c_dual_tail_models"]:
        hgb_specs.append(
            ("c_hgb_dual_tail_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "identity", "squared_error", w_dual_tail, man_mode, True)
        )
        hgb_specs.append(
            ("c_hgb_q42_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "identity", "quantile", None, man_mode, True)
        )
    if (
        cfg.get("enable_c_asym_oof", True)
        and len(x_train) >= 60
        and _remaining_race_s(deadline_mono) >= (2.4 if is_large_c else 0.25)
    ):
        asym_res = _compute_c_asym_oof_predictions(
            x_train,
            y_train,
            x_tr_hgb_m=x_tr_hgb_m,
            use_manifold=bool(cfg["enable_c_manifold"]),
            strict_infold=bool(cfg.get("enable_c_strict_infold_asym_oof", False)),
            is_large_c=is_large_c,
            seed=seed,
        )
        if asym_res is not None:
            _, w_asym_oof = asym_res
            hgb_specs.append(
                ("c_hgb_asym_oof_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 8.0, "identity", "squared_error", w_asym_oof, man_mode, True)
            )
    hgb_specs.extend([
        ("c_hgb_mse_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "identity", "squared_error", None, man_mode, False),
        ("c_hgb_sqrt_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "sqrt", "squared_error", None, man_mode, True),
    ])
    # V19 SDK 1.0.5 zero-gray-zone boundary: never fit Task C training weights on x_va.
    hgb_specs.append(
        ("c_hgb_log1p_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "log1p", "squared_error", None, man_mode, True)
    )
    hgb_specs.append(
        ("c_hgb_mse", n_iter, 4, 0.09, min_leaf, 8.0, "identity", "squared_error", None, "hgb_hi", False)
    )

    hgb_records: dict[str, dict[str, Any]] = {}
    hgb_specs_map: dict[str, dict[str, Any]] = {}
    for cid, max_it, max_d, lr_h, min_l, l2_r, tmode, loss_fn, s_weights, feat_mode, expose_standalone in hgb_specs:
        req_s = est_hgb_s * (1.4 if cid == "c_hgb_mse" and is_large_c else 0.9)
        if _remaining_race_s(deadline_mono) < req_s:
            truncated_stages.append(cid)
            if cid in ("c_hgb_mse", "c_hgb_iw"):
                continue
            break
        t1 = time.perf_counter()
        hgb_kwargs: dict[str, Any] = {
            "loss": loss_fn,
            "max_iter": max_it,
            "max_depth": max_d,
            "learning_rate": lr_h,
            "min_samples_leaf": min_l,
            "l2_regularization": l2_r,
            "random_state": seed,
        }
        if loss_fn == "quantile":
            hgb_kwargs["quantile"] = 0.42
        hgb = HistGradientBoostingRegressor(**hgb_kwargs)
        if tmode == "log1p":
            y_fit = np.log1p(y_train)
            family_name = "hgb_log1p"
        elif tmode == "sqrt":
            y_fit = np.sqrt(np.maximum(0.0, y_train))
            family_name = "hgb_sqrt"
        elif loss_fn == "quantile":
            y_fit = y_train
            family_name = "hgb_quantile"
        else:
            y_fit = y_train
            family_name = "hgb"
        x_h_tr = x_tr_hgb_m if feat_mode == "hgb_manifold" else x_tr_hgb
        x_h_va = x_va_hgb_m if feat_mode == "hgb_manifold" else x_va_hgb
        hgb.fit(x_h_tr, y_fit, sample_weight=s_weights)
        fit_h_wall = time.perf_counter() - t1
        if is_large_c and max_d >= 5:
            est_hgb_s = max(est_hgb_s, min(2.8, fit_h_wall * 1.05))
        comp = HybridComponent(
            name=cid,
            family=family_name,
            weight=0.75,
            estimator=hgb,
            transformer=transformer,
            target_transform=tmode,
            transform_mode=feat_mode,
            y_cap=y_cap,
        )
        raw_h = hgb.predict(x_h_va)
        if tmode == "log1p":
            pred_h = np.maximum(0.0, np.expm1(np.clip(raw_h, 0.0, 12.0)))
        elif tmode == "sqrt":
            s_raw = np.maximum(0.0, raw_h)
            pred_h = s_raw * s_raw
        else:
            pred_h = np.maximum(0.0, raw_h)
        if y_cap is not None:
            pred_h = np.minimum(pred_h, y_cap)
        comp_va_raw[cid] = pred_h
        bundle = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp, 0.75)],
            base_weight=0.25,
            metadata={"max_iter": max_it, "max_depth": max_d, "target_transform": tmode, "loss": loss_fn, "base_mlp_weight": 0.25},
            y_cap=y_cap,
            enable_tree_bloat_guard=guard_trees,
        )
        rec = _make_record(
            cid,
            comp.family,
            {"max_iter": max_it, "max_depth": max_d, "target_transform": tmode, "loss": loss_fn},
            bundle,
            _fast_c_preds(bundle),
            feat_time + (time.perf_counter() - t1),
        )
        if expose_standalone:
            records.append(rec)
            if first_hybrid_s is None:
                first_hybrid_s = round(time.perf_counter() - t_start, 4)
        hgb_records[cid] = rec
        hgb_specs_map[cid] = {
            "max_iter": max_it,
            "max_depth": max_d,
            "lr": lr_h,
            "min_samples_leaf": min_l,
            "l2": l2_r,
            "tmode": tmode,
            "loss": loss_fn,
            "sample_weight": s_weights,
            "feat_mode": feat_mode,
        }

    h_et: dict[str, Any] | None = None
    if (
        cfg.get("enable_c_extratrees", False)
        and len(x_train) >= 60
        and _remaining_race_s(deadline_mono) >= (2.8 if is_large_c else 0.35)
    ):
        t1 = time.perf_counter()
        et_kwargs: dict[str, Any] = {
            "n_estimators": 40,
            "max_depth": 12,
            "min_samples_leaf": 25 if is_large_c else max(2, min(15, len(x_train) // 25)),
            "max_features": 0.7,
            "n_jobs": 1,
            "random_state": seed,
        }
        if is_large_c:
            et_kwargs["bootstrap"] = True
            et_kwargs["max_samples"] = 0.45
        et_est = ExtraTreesRegressor(**et_kwargs)
        et_est.fit(x_tr_hgb_m, y_train)
        comp_et = HybridComponent(
            name="c_et_man",
            family="et",
            weight=0.75,
            estimator=et_est,
            transformer=transformer,
            target_transform="identity",
            transform_mode=man_mode,
            y_cap=y_cap,
        )
        pred_et = np.maximum(0.0, np.asarray(et_est.predict(x_va_hgb_m), dtype=np.float64))
        if y_cap is not None:
            pred_et = np.minimum(pred_et, y_cap)
        comp_va_raw["c_et_man"] = pred_et
        bundle_et = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp_et, 0.75)],
            base_weight=0.25,
            metadata={"n_estimators": 40, "max_depth": 12, "base_mlp_weight": 0.25},
            y_cap=y_cap,
            enable_tree_bloat_guard=guard_trees,
        )
        h_et = _make_record(
            "c_et_man",
            "et",
            {"n_estimators": 40, "max_depth": 12},
            bundle_et,
            _fast_c_preds(bundle_et),
            feat_time + (time.perf_counter() - t1),
        )
        records.append(h_et)
    elif cfg.get("enable_c_extratrees", False) and len(x_train) >= 60:
        truncated_stages.append("c_et_man")

    ens_records: list[dict[str, Any]] = []

    def _build_c_ens(cid: str, weighted_recs: list[tuple[dict[str, Any], float]], mlp_w: float) -> None:
        ext = [
            (next(c for c in rec["model_obj"].components if c.family != "base_mlp"), w)
            for rec, w in weighted_recs
        ]
        ens_bundle = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=ext,
            base_weight=mlp_w,
            metadata={"candidate_id": cid, "n_regimes": transformer.n_regimes_},
            y_cap=y_cap,
            enable_tree_bloat_guard=guard_trees,
        )
        rec_e = _make_record(
            cid,
            "ensemble",
            {"components": [c.name for c in ens_bundle.components]},
            ens_bundle,
            _fast_c_preds(ens_bundle),
            0.002,
        )
        records.append(rec_e)
        ens_records.append(rec_e)

    r_std = ridge_records.get("c_ridge_quad_a100")
    r_man = ridge_records.get("c_ridge_quad_man") or r_std
    h_mse = hgb_records.get("c_hgb_mse")
    h_d5 = hgb_records.get("c_hgb_mse_d5")
    h_log = hgb_records.get("c_hgb_log1p")
    h_log_d5 = hgb_records.get("c_hgb_log1p_d5")
    h_sqrt_d5 = hgb_records.get("c_hgb_sqrt_d5")
    h_dual = hgb_records.get("c_hgb_dual_tail_d5")
    h_asym = hgb_records.get("c_hgb_asym_oof_d5")
    h_q42 = hgb_records.get("c_hgb_q42_d5")
    h_iw = hgb_records.get("c_hgb_iw")
    h_log_any = h_log_d5 or h_log

    if h_asym and h_sqrt_d5 and h_q42 and r_man:
        _build_c_ens(
            "c_ens_asym_man",
            [(h_asym, 0.30), (h_sqrt_d5, 0.25), (h_q42, 0.15), (r_man, 0.15)],
            0.15,
        )
    if h_asym and h_dual and h_log_any and r_man:
        _build_c_ens(
            "c_ens_asym_dual_guard",
            [(h_asym, 0.25), (h_dual, 0.25), (h_log_any, 0.10), (r_man, 0.20)],
            0.20,
        )
    if h_asym and h_dual and r_man:
        _build_c_ens(
            "c_ens_asym_dual_shield",
            [(h_asym, 0.25), (h_dual, 0.25), (r_man, 0.25)],
            0.25,
        )
    if h_et and (h_dual or h_d5) and (h_sqrt_d5 or h_log_any) and r_man:
        _build_c_ens(
            "c_ens_hgb_et_man",
            [(h_dual or h_d5, 0.30), (h_et, 0.25), (h_sqrt_d5 or h_log_any, 0.15), (r_man, 0.15)],
            0.15,
        )
    if h_asym and h_et and h_sqrt_d5 and r_man:
        _build_c_ens(
            "c_ens_asym_et_man",
            [(h_asym, 0.30), (h_et, 0.25), (h_sqrt_d5, 0.15), (r_man, 0.15)],
            0.15,
        )
    if h_dual and h_sqrt_d5 and h_q42 and r_man:
        _build_c_ens(
            "c_ens_dual_tail_man",
            [(h_dual, 0.30), (h_sqrt_d5, 0.25), (h_q42, 0.15), (r_man, 0.15)],
            0.15,
        )
    if h_dual and h_d5 and h_log_any and r_man:
        _build_c_ens(
            "c_ens_d5_dual_guard",
            [(h_dual, 0.25), (h_d5, 0.20), (h_log_any, 0.15), (r_man, 0.20)],
            0.20,
        )
    if h_dual and h_sqrt_d5 and h_q42 and h_log_any and r_man:
        _build_c_ens(
            "c_ens_nasa_shield_man",
            [(h_dual, 0.25), (h_sqrt_d5, 0.20), (h_q42, 0.15), (h_log_any, 0.15), (r_man, 0.15)],
            0.10,
        )
    if cfg["enable_c_manifold"] and h_d5 and h_sqrt_d5 and h_log_any and r_man:
        _build_c_ens(
            "c_ens_d5_manifold",
            [(h_d5, 0.25), (h_sqrt_d5, 0.25), (h_log_any, 0.15), (r_man, 0.20)],
            0.15,
        )
    if h_d5 and h_log and h_log_d5 and h_sqrt_d5 and r_std:
        _build_c_ens(
            "c_ens_d5_nasa_guard",
            [(h_d5, 0.20), (h_sqrt_d5, 0.15), (h_log_d5, 0.10), (h_log, 0.10), (r_std, 0.25)],
            0.20,
        )
    if h_sqrt_d5 and h_log_d5 and r_std:
        _build_c_ens("c_ens_sqrt_log_d5", [(h_sqrt_d5, 0.30), (h_log_d5, 0.30), (r_std, 0.20)], 0.20)
    if h_d5 and h_log and h_log_d5 and r_std:
        _build_c_ens("c_ens_d5_logd5", [(h_d5, 0.30), (h_log, 0.10), (h_log_d5, 0.10), (r_std, 0.25)], 0.25)
    if h_d5 and h_log and r_std:
        _build_c_ens("c_ens_d5_balanced", [(h_d5, 0.35), (h_log, 0.15), (r_std, 0.25)], 0.25)
    if h_d5 and h_mse and h_log and r_std:
        _build_c_ens("c_ens_d5_low_mix", [(h_d5, 0.20), (h_mse, 0.15), (h_log, 0.15), (r_std, 0.25)], 0.25)
    if h_mse and h_log and r_std:
        _build_c_ens("c_ens_balanced", [(h_mse, 0.35), (h_log, 0.15), (r_std, 0.25)], 0.25)
        _build_c_ens("c_ens_tail_safe", [(h_mse, 0.25), (h_log, 0.15), (r_std, 0.30)], 0.30)
        _build_c_ens("c_ens_mlp_ridge_hgb", [(h_mse, 0.25), (r_std, 0.35)], 0.40)
    if h_log and r_std:
        _build_c_ens("c_ens_log_ridge_mlp", [(h_log, 0.35), (r_std, 0.35)], 0.30)
    elif h_mse and r_std:
        _build_c_ens("c_ens_hgb_ridge_mlp", [(h_mse, 0.30), (r_std, 0.35)], 0.35)

    c_oof_res = None
    if (cfg["enable_simplex_opt"] or cfg["enable_c_risk_adjuster"]) and len(hgb_records) >= 2:
        oof_cid_list = [
            "c_hgb_dual_tail_d5",
            "c_hgb_asym_oof_d5",
            "c_hgb_mse_d5",
            "c_hgb_sqrt_d5",
            "c_hgb_log1p_d5" if "c_hgb_log1p_d5" in hgb_specs_map else "c_hgb_log1p",
            "c_hgb_q42_d5",
        ]
        if "c_hgb_iw" in hgb_specs_map:
            oof_cid_list.append("c_hgb_iw")
        prioritized_oof_cids = [cid for cid in oof_cid_list if cid in hgb_specs_map]
        c_oof_res = _compute_c_oof_predictions(
            parent_bundle,
            x_train,
            y_train,
            c_bs,
            y_cap,
            cfg["enable_c_manifold"],
            hgb_specs_map,
            prioritized_oof_cids,
            cpu_budget_s=cpu_budget_s,
            seed=seed,
            deadline_mono=deadline_mono,
        )

    if cfg["enable_simplex_opt"] and len(hgb_records) >= 2 and _remaining_race_s(deadline_mono) > 0.10:
        c_simplex_pool = [
            rec for rec in (h_dual, h_asym, h_d5, h_sqrt_d5, h_q42, h_iw, h_log_d5, h_log, r_man)
            if rec is not None
        ]
        oof_mlp_arr = c_oof_res[0] if c_oof_res is not None else None
        comp_oof_map = c_oof_res[1] if c_oof_res is not None else None
        rec_c_simplex = _optimize_c_simplex_ensemble(
            round_index,
            mlp_bundle,
            oof_mlp_arr,
            comp_oof_map,
            c_simplex_pool,
            y_train,
            x_val,
            y_cap=y_cap,
            n_regimes=transformer.n_regimes_,
            guard_trees=guard_trees,
        )
        if rec_c_simplex is not None:
            records.append(rec_c_simplex)
            ens_records.append(rec_c_simplex)

    # Piecewise gated risk calibration on top-3 ensembles strictly via training contiguous-block OOF (zero y_val)
    if cfg["enable_c_risk_adjuster"] and c_oof_res is not None and ens_records and _remaining_race_s(deadline_mono) > 0.10:
        oof_mlp_arr, comp_oof_map, r_recon_oof, d_regime_oof = c_oof_res

        def _ens_oof_preds_and_convex(bundle: HybridBundle) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]] | None:
            out_oof = np.zeros(len(y_train), dtype=np.float64)
            conv_oof: list[tuple[float, np.ndarray]] = []
            for comp in bundle.components:
                if comp.is_residual:
                    return None
                if comp.family == "base_mlp" and comp.mlp_override is None and bundle.base_mlp is mlp_bundle.base_mlp:
                    part = oof_mlp_arr
                elif comp.name in comp_oof_map:
                    part = comp_oof_map[comp.name]
                else:
                    return None
                conv_oof.append((float(comp.weight), part))
                out_oof += float(comp.weight) * part
            out_oof = np.where(np.isfinite(out_oof), np.maximum(0.0, out_oof), 0.0)
            if bundle.y_cap is not None:
                out_oof = np.minimum(out_oof, float(bundle.y_cap))
            return out_oof, conv_oof

        scored_ens: list[tuple[float, dict[str, Any], np.ndarray, list[tuple[float, np.ndarray]]]] = []
        for ens_rec in ens_records:
            oof_pair = _ens_oof_preds_and_convex(ens_rec["model_obj"])
            if oof_pair is None:
                continue
            mu_oof_e, conv_oof_e = oof_pair
            nasa_oof, _ = _c_nasa_and_low_p95(mu_oof_e, y_train)
            sc = _rmse(mu_oof_e, y_train) + 2.5 * math.log1p(max(0.0, nasa_oof))
            scored_ens.append((sc, ens_rec, mu_oof_e, conv_oof_e))

        scored_ens.sort(key=lambda item: item[0])
        for _, ens_rec, mu_oof_e, conv_oof_e in scored_ens[:3]:
            cal_res = _calibrate_c_risk_bundle(
                ens_rec["model_obj"],
                mu_oof_e,
                conv_oof_e,
                r_recon_oof,
                d_regime_oof,
                d_ood_thr,
                y_train,
                transformer,
                x_val,
                relax_oof_gate=cfg.get("enable_c_oof_risk_relax", True),
            )
            if cal_res is not None:
                cal_bundle, cal_preds, ra_params = cal_res
                records.append(
                    _make_record(
                        f"{ens_rec['candidate_id']}_riskcal",
                        "ensemble",
                        {**ens_rec["params"], **ra_params, "risk_calibrated": True},
                        cal_bundle,
                        cal_preds,
                        0.005,
                    )
                )

    # Tier 4 (Deferred): Full-train BaseMLP inference + residual Ridge/HGB only when budget remains
    resid_records: list[dict[str, Any]] = []
    est_resid_s = 1.2 if is_large_c else 0.25
    if _remaining_race_s(deadline_mono) >= est_resid_s:
        mlp_tr = mlp_bundle.base_mlp.predict(x_train)
        r_train = y_train - mlp_tr
        for cid, alpha, weights in (
            ("c_resid_ridge_quad", 100.0, None),
            ("c_resid_ridge_low", 100.0, w_low),
        ):
            if _remaining_race_s(deadline_mono) <= 0.05:
                truncated_stages.append(cid)
                break
            t1 = time.perf_counter()
            ridge = Ridge(alpha=alpha, random_state=seed)
            ridge.fit(x_tr_quad, r_train, sample_weight=weights)
            comp = HybridComponent(
                name=cid,
                family="ridge",
                weight=1.0,
                estimator=ridge,
                transformer=transformer,
                transform_mode="quad_hi",
                coef=ridge.coef_.copy(),
                intercept=float(ridge.intercept_),
                is_residual=True,
            )
            comp_va_raw[cid] = np.asarray(x_va_quad @ comp.coef + float(comp.intercept), dtype=np.float64)
            bundle = _anchored_bundle(
                dataset_key="C",
                task="regression",
                family="residual_ridge",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                base_weight=1.0,
                residual_comps=[(comp, 1.0)],
                metadata={"alpha": alpha, "n_regimes": transformer.n_regimes_, "residual_over": "continued_base_mlp"},
                y_cap=y_cap,
                enable_tree_bloat_guard=guard_trees,
            )
            rec = _make_record(
                cid,
                "residual_ridge",
                {"alpha": alpha, "n_regimes": transformer.n_regimes_},
                bundle,
                _fast_c_preds(bundle),
                feat_time + (time.perf_counter() - t1),
            )
            records.append(rec)
            resid_records.append(rec)

        if len(x_train) <= 50_000 and _remaining_race_s(deadline_mono) >= 0.30:
            t1 = time.perf_counter()
            hgb_r = HistGradientBoostingRegressor(
                max_iter=n_iter,
                max_depth=5,
                learning_rate=0.09,
                min_samples_leaf=min_leaf,
                l2_regularization=3.0,
                random_state=seed,
            )
            hgb_r.fit(x_tr_hgb, r_train)
            fit_t = feat_time + (time.perf_counter() - t1)
            raw_hr = np.asarray(hgb_r.predict(x_va_hgb), dtype=np.float64)
            for gamma in (1.0, 0.85):
                cid = "c_resid_hgb_mse" if gamma == 1.0 else "c_resid_hgb_g85"
                comp = HybridComponent(
                    name=cid,
                    family="hgb",
                    weight=gamma,
                    estimator=hgb_r,
                    transformer=transformer,
                    target_transform="identity",
                    transform_mode="hgb_hi",
                    is_residual=True,
                )
                comp_va_raw[cid] = raw_hr
                bundle = _anchored_bundle(
                    dataset_key="C",
                    task="regression",
                    family="residual_hgb",
                    round_index=round_index,
                    mlp_bundle=mlp_bundle,
                    base_weight=1.0,
                    residual_comps=[(comp, gamma)],
                    metadata={"max_iter": n_iter, "gamma": gamma, "residual_over": "continued_base_mlp"},
                    y_cap=y_cap,
                    enable_tree_bloat_guard=guard_trees,
                )
                rec = _make_record(
                    cid,
                    "residual_hgb",
                    {"max_iter": n_iter, "gamma": gamma},
                    bundle,
                    _fast_c_preds(bundle),
                    fit_t,
                )
                records.append(rec)
                resid_records.append(rec)
    else:
        truncated_stages.append("c_residuals")

    # Direct damped parent-residual HGB for late-drift regime tail spikes (e.g. R9 NASA jump)
    est_parent_resid = 5.0 if is_large_c else 0.30
    if (
        round_index > 1
        and not parent_bundle.is_plain_base_mlp
        and _remaining_race_s(deadline_mono) >= est_parent_resid
    ):
        t1 = time.perf_counter()
        parent_tr_c = predict_batch(parent_bundle, x_train)
        parent_va_c = predict_batch(parent_bundle, x_val)
        r_parent_c = np.clip(y_train - parent_tr_c, -180.0, 180.0)
        # Emphasize low-RUL and parent overestimate rows to curb asymmetric NASA spikes
        w_parent_c = np.where((y_train < 105.0) | (r_parent_c < -15.0), 1.6, 1.0)
        hgb_pc = HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=3,
            learning_rate=0.07,
            min_samples_leaf=min(100, max(10, len(x_train) // 20)),
            l2_regularization=12.0,
            random_state=seed,
        )
        x_pc_tr = x_tr_hgb_m if cfg["enable_c_manifold"] else x_tr_hgb
        x_pc_va = x_va_hgb_m if cfg["enable_c_manifold"] else x_va_hgb
        hgb_pc.fit(x_pc_tr, r_parent_c, sample_weight=w_parent_c)
        fit_t_pc = feat_time + (time.perf_counter() - t1)
        va_pc_raw = np.asarray(hgb_pc.predict(x_pc_va), dtype=np.float64)
        for gamma in (0.35, 0.20):
            cid = f"c_resid_parent_hgb_g{int(round(gamma * 100))}"
            comp_pc = HybridComponent(
                name=cid,
                family="hgb",
                weight=gamma,
                estimator=hgb_pc,
                transformer=transformer,
                target_transform="identity",
                transform_mode=man_mode,
                is_residual=True,
            )
            bundle_pc = _parent_residual_bundle(
                parent_bundle,
                [(comp_pc, gamma)],
                family="residual_hgb",
                metadata={"residual_over": "parent_bundle", "gamma": gamma, "max_depth": 3},
                enable_tree_bloat_guard=guard_trees,
            )
            records.append(
                _make_record(
                    cid,
                    "residual_hgb",
                    {"residual_over": "parent_bundle", "gamma": gamma},
                    bundle_pc,
                    predict_batch(bundle_pc, x_val),
                    fit_t_pc,
                )
            )

    if len(resid_records) >= 2:
        resid_records.sort(key=lambda r: _rmse(r["val_preds"], y_val))
        r1 = resid_records[0]["model_obj"].components[1]
        r2 = resid_records[1]["model_obj"].components[1]
        if r1.name != r2.name:
            ens_res = _anchored_bundle(
                dataset_key="C",
                task="regression",
                family="residual_ensemble",
                round_index=round_index,
                mlp_bundle=mlp_bundle,
                base_weight=1.0,
                residual_comps=[(r1, 0.65 * r1.weight), (r2, 0.35 * r2.weight)],
                metadata={"type": "continued_mlp+dual_residual"},
                y_cap=y_cap,
                enable_tree_bloat_guard=guard_trees,
            )
            records.append(
                _make_record(
                    "c_ens_resid_mix",
                    "residual_ensemble",
                    {"r1": r1.name, "r2": r2.name},
                    ens_res,
                    _fast_c_preds(ens_res),
                    0.001,
                )
            )

    non_parent_res_c = [r for r in records if (r.get("params") or {}).get("residual_over") != "parent_bundle"]
    if non_parent_res_c:
        anchors: list[dict[str, Any]] = [min(non_parent_res_c, key=lambda r: _rmse(r["val_preds"], y_val))]
        ens_bal = next((r for r in records if r["candidate_id"] == "c_ens_balanced"), None)
        if ens_bal is not None and ens_bal["candidate_id"] != anchors[0]["candidate_id"]:
            anchors.append(ens_bal)
        for anchor in anchors:
            prefix = "c_blend_parent" if anchor is anchors[0] else "c_bal_parent"
            for alpha in (0.7, 0.5, 0.3, 0.15):
                cid = f"{prefix}_{int(alpha * 100)}"
                blended = blend_bundles(
                    anchor["model_obj"],
                    parent_bundle,
                    alpha,
                    candidate_id=cid,
                    enable_tree_bloat_guard=guard_trees,
                )
                records.append(
                    _make_record(
                        cid,
                        "ensemble",
                        {"base": anchor["candidate_id"], "alpha": alpha, "anchor": "parent"},
                        blended,
                        _fast_c_preds(blended),
                        0.001,
                    )
                )
    if telemetry is not None:
        telemetry.update(
            mlp_fit_s=mlp_fit_s,
            feat_s=round(feat_time, 4),
            time_to_first_hybrid_s=first_hybrid_s,
            truncated_stages=truncated_stages,
            race_wall_s=round(time.perf_counter() - t_start, 4),
        )
    return records


def race_candidates(
    dataset_key: str,
    round_index: int,
    parent_bundle: HybridBundle,
    x_train: np.ndarray,
    y_train: np.ndarray,
    meta_train: list[dict[str, Any] | None] | None,
    x_val: np.ndarray,
    y_val: np.ndarray,
    meta_val: list[dict[str, Any] | None] | None = None,
    *,
    cpu_budget_s: float = 4.0,
    deadline_s: float | None = None,
    telemetry: dict[str, Any] | None = None,
    seed: int = 42,
    phase1_config: dict[str, Any] | None = None,
    shift_info: dict[str, Any] | None = None,
    drift_regime: str = "STABLE_ACCUMULATION",
) -> list[dict[str, Any]]:
    """Train and evaluate candidate models within budget; return list of candidate records."""
    del meta_train, meta_val  # Never rely on meta fields for training or prediction.
    if dataset_key not in TASKS:
        raise ValueError(f"unsupported dataset_key: {dataset_key!r}")
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_va = np.asarray(x_val, dtype=np.float64)
    y_tr = np.asarray(y_train)
    y_va = np.asarray(y_val)
    if not len(x_tr) or not len(x_va):
        raise ValueError("train and validation matrices must be non-empty")

    t_entry = time.perf_counter()
    cfg = _resolve_phase1_config(phase1_config)
    resolved_shift = shift_info
    if dataset_key == "A":
        # SDK 1.0.5 strict compliance: Task A training weights MUST NOT fit on x_va or y_val.
        if cfg.get("enable_a_train_only_chrono_shift", False) and cfg["enable_iw_drift"]:
            shift_tf = task_a_aligned_shift_transform if cfg.get("enable_a_aligned_shift", True) else None
            resolved_shift = train_only_chronological_shift(x_tr, seed=seed, transform_fn=shift_tf)
        else:
            resolved_shift = None
    else:
        # V19 SDK 1.0.5 zero-gray-zone boundary: B and C NEVER fit training weights on x_va.
        # Keep caller-provided shift_info (if any) strictly for read-only domain_auc telemetry.
        resolved_shift = None
    pre_elapsed = time.perf_counter() - t_entry
    eff_budget_s = max(0.25, float(cpu_budget_s) - pre_elapsed)

    if dataset_key == "A":
        t_a = time.perf_counter()
        recs = _race_task_a(
            round_index, parent_bundle, x_tr, y_tr, x_va, y_va, eff_budget_s, seed,
            cfg=cfg, shift_info=resolved_shift,
        )
        if telemetry is not None:
            telemetry.update(
                time_to_first_hybrid_s=round(recs[1]["train_wall_s"], 4) if len(recs) > 1 else None,
                truncated_stages=[],
                race_wall_s=round(time.perf_counter() - t_a, 4),
                domain_auc=resolved_shift.get("domain_auc") if resolved_shift else None,
            )
        return recs
    if dataset_key == "B":
        recs = _race_task_b(
            round_index, parent_bundle, x_tr, y_tr, x_va, y_va, eff_budget_s, seed,
            deadline_s=deadline_s, telemetry=telemetry, phase1_config=cfg,
            shift_info=resolved_shift, drift_regime=drift_regime,
        )
    else:
        recs = _race_task_c(
            round_index, parent_bundle, x_tr, y_tr, x_va, y_va, eff_budget_s, seed,
            deadline_s=deadline_s, telemetry=telemetry, phase1_config=cfg,
            shift_info=resolved_shift, drift_regime=drift_regime,
        )
    diag_shift = resolved_shift if resolved_shift is not None else shift_info
    if telemetry is not None and diag_shift is not None:
        telemetry["domain_auc"] = diag_shift.get("domain_auc")
    return recs


def bundle_sha256(directory: str | Path, paths: list[str]) -> str:
    """Compute combined deterministic SHA-256 over serialized checkpoint paths."""
    digest = hashlib.sha256()
    base = Path(directory)
    for rel in sorted(paths):
        digest.update(rel.encode("utf-8"))
        digest.update((base / rel).read_bytes())
    return digest.hexdigest()
