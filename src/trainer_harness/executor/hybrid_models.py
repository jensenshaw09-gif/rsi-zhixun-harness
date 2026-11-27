"""Fast, deterministic hybrid model engine for Tasks A, B, and C.

Preserves official BaseMLP compatibility for Round-1 initialization,
safety-floor ensembling, and deterministic serialization alongside sklearn
models within strict single-thread CPU and wall-time budgets.
"""

from __future__ import annotations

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
import sys
import tempfile
import time
from typing import Any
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

from .hybrid_features import (
    CLASSES,
    FEATURE_DIMS,
    TASKS,
    TaskAFeatureTransformer,
    TaskBFeatureTransformer,
    TaskCFeatureTransformer,
    extract_one_list,
)

HYBRID_BUNDLE_FORMAT = "contest.hybrid-bundle.v1"
HYBRID_MODEL_FILENAME = "hybrid_model.pkl"
BASE_CHECKPOINT_FILENAME = "checkpoint.npz"
MAX_COMPONENTS = 8
MIN_COMPONENT_WEIGHT = 0.02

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
        }

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> "HybridComponent":
        payload = dict(data)
        payload.setdefault("is_residual", False)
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

    @property
    def is_plain_base_mlp(self) -> bool:
        return (
            len(self.components) == 1
            and self.components[0].family == "base_mlp"
            and self.components[0].mlp_override is None
            and self.post_refiner is None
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
        return comp.transformer.transform_raw(x)
    if comp.transform_mode == "quad":
        return comp.transformer.transform_quad(x)
    if comp.transform_mode == "quad_hi":
        return comp.transformer.transform_quad_hi(x)
    if comp.transform_mode == "hgb_hi":
        return comp.transformer.transform_hgb_hi(x)
    return comp.transformer.transform_hgb(x)


def _predict_component(bundle: HybridBundle, comp: HybridComponent, x: np.ndarray) -> np.ndarray:
    if comp.family == "base_mlp":
        mlp = comp.mlp_override if comp.mlp_override is not None else bundle.base_mlp
        return mlp.predict(x)

    x_trans = _transform_for_component(bundle.dataset_key, comp, x)
    if bundle.dataset_key == "A":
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
    return arr if comp.is_residual else np.maximum(0.0, arr)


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

    if not bundle.components:
        out = bundle.base_mlp.predict(arr)
    elif bundle.dataset_key == "A":
        out = np.zeros((len(arr), 6), dtype=np.float64)
        for comp in bundle.components:
            out += comp.weight * _predict_component(bundle, comp, arr)
    else:
        out = np.zeros(len(arr), dtype=np.float64)
        for comp in bundle.components:
            out += comp.weight * _predict_component(bundle, comp, arr)

    if bundle.dataset_key == "A":
        if bundle.post_refiner is not None:
            out = _apply_post_refiner_batch(out, bundle.post_refiner, arr)
        return _break_classification_ties(out)
    out = np.where(np.isfinite(out), np.maximum(0.0, out), 0.0)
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
        return comp.transformer.transform_raw_list(row)
    if comp.transform_mode == "quad":
        return comp.transformer.transform_quad_list(row)
    if comp.transform_mode == "quad_hi":
        return comp.transformer.transform_quad_hi_list(row)
    if comp.transform_mode == "hgb_hi":
        return comp.transformer.transform_hgb_hi_list(row)
    return comp.transformer.transform_hgb_list(row)


def _predict_component_one(bundle: HybridBundle, comp: HybridComponent, row: list[float]) -> Any:
    if comp.family == "base_mlp":
        mlp = comp.mlp_override if comp.mlp_override is not None else bundle.base_mlp
        return _predict_base_mlp_one(mlp, row)

    feats = _transform_one_list(bundle.dataset_key, comp, row)
    if bundle.dataset_key == "A":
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
    return pred if pred > 0.0 else 0.0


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

    if not bundle.components:
        val = float(_predict_base_mlp_one(bundle.base_mlp, row_list))
    else:
        val = 0.0
        for comp in bundle.components:
            val += comp.weight * float(_predict_component_one(bundle, comp, row_list))
    if not math.isfinite(val) or val < 0.0:
        val = 0.0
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
        hybrid_path.write_bytes(pickle.dumps(payload, protocol=4))
        paths.append(HYBRID_MODEL_FILENAME)
    return paths


def _normalize_components(components: list[HybridComponent]) -> list[HybridComponent]:
    """Normalize convex base/hybrid components separately from signed residual boosters."""
    convex: list[HybridComponent] = []
    residuals: list[HybridComponent] = []
    base_weight = 0.0
    for comp in components:
        if comp.is_residual:
            if abs(comp.weight) >= MIN_COMPONENT_WEIGHT:
                residuals.append(copy.copy(comp))
            continue
        if comp.weight <= 0.0:
            continue
        if comp.family == "base_mlp" and comp.mlp_override is None:
            base_weight += comp.weight
        else:
            convex.append(copy.copy(comp))
    if base_weight > 0.0:
        convex.append(HybridComponent(name="base_mlp", family="base_mlp", weight=base_weight))

    convex = [c for c in convex if c.weight >= MIN_COMPONENT_WEIGHT]
    if not convex:
        convex = [HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)]
    convex.sort(key=lambda c: (-c.weight, c.name))
    residuals.sort(key=lambda c: (-abs(c.weight), c.name))
    residuals = residuals[: min(3, max(0, MAX_COMPONENTS - 1))]
    convex = convex[: max(1, MAX_COMPONENTS - len(residuals))]
    total = sum(c.weight for c in convex)
    for comp in convex:
        comp.weight = float(comp.weight / total)
    return [*convex, *residuals]


def _parent_residual_bundle(
    parent_bundle: HybridBundle,
    residual_comps: list[tuple[HybridComponent, float]],
    *,
    family: str,
    metadata: dict[str, Any] | None = None,
) -> HybridBundle:
    """Attach damped residual corrector(s) directly on top of the active parent_bundle."""
    comps = [copy.copy(c) for c in parent_bundle.components]
    for comp, weight in residual_comps:
        res_copy = copy.copy(comp)
        res_copy.is_residual = True
        res_copy.weight = float(weight)
        comps.append(res_copy)
    return HybridBundle(
        dataset_key=parent_bundle.dataset_key,
        task=parent_bundle.task,
        family=family,
        round_index=parent_bundle.round_index,
        base_mlp=parent_bundle.base_mlp,
        base_mlp_bytes=parent_bundle.base_mlp_bytes,
        components=_normalize_components(comps),
        metadata=dict(metadata or {}),
    )


def blend_bundles(
    new_bundle: HybridBundle,
    parent_bundle: HybridBundle,
    alpha: float,
    *,
    candidate_id: str | None = None,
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

    scaled: list[HybridComponent] = []
    for comp in new_bundle.components:
        c = copy.copy(comp)
        c.weight = comp.weight * alpha
        scaled.append(c)

    parent_differs = new_bundle.base_mlp_bytes != parent_bundle.base_mlp_bytes
    for comp in parent_bundle.components:
        c = copy.copy(comp)
        c.weight = comp.weight * (1.0 - alpha)
        if c.family == "base_mlp" and c.mlp_override is None and parent_differs:
            c.mlp_override = _clone_base_mlp(parent_bundle.base_mlp)
        scaled.append(c)

    out_base_mlp = new_bundle.base_mlp
    out_base_mlp_bytes = new_bundle.base_mlp_bytes
    components = _normalize_components(scaled)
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
) -> HybridBundle:
    comps: list[HybridComponent] = []
    if base_weight > 0.0:
        comps.append(HybridComponent(name="base_mlp", family="base_mlp", weight=float(base_weight)))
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
    return HybridBundle(
        dataset_key=dataset_key,
        task=task,
        family=family,
        round_index=round_index,
        base_mlp=mlp_bundle.base_mlp,
        base_mlp_bytes=mlp_bundle.base_mlp_bytes,
        components=_normalize_components(comps),
        metadata=dict(metadata or {}),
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
) -> list[dict[str, Any]]:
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

    best_lr: dict[str, Any] | None = None
    rec_z_cand = next((r for r in lr_records if r["candidate_id"] == "a_lr_sensor_z_c0.5"), None)
    if lr_records:
        lr_records.sort(key=lambda r: _macro_f1(r["val_preds"], y_val), reverse=True)
        best_lr = lr_records[0]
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
    return records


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
) -> list[dict[str, Any]]:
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

    est_b_hgb = 0.25 if len(x_train) > 2000 else 0.05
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

    # Direct damped parent-residual correction on dimensionless features for R8-style window shifts
    if round_index > 1 and not parent_bundle.is_plain_base_mlp and _remaining_race_s(deadline_mono) > 0.35:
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
            )
            records.append(
                _make_record(
                    cid,
                    "residual_ridge",
                    {"residual_over": "parent_bundle", "gamma": gamma},
                    bundle_pb,
                    np.maximum(0.0, parent_va_b + gamma * va_pb_ridge),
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
            va_pb_hgb = np.asarray(hgb_pb.predict(transformer.transform_v15_raw(x_val)), dtype=np.float64)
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
                )
                records.append(
                    _make_record(
                        cid,
                        "residual_hgb",
                        {"residual_over": "parent_bundle", "gamma": gamma},
                        bundle_pbh,
                        np.maximum(0.0, parent_va_b + gamma * va_pb_hgb),
                        fit_t_pbh,
                    )
                )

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

    hgb_records: dict[str, dict[str, Any]] = {}
    if x_tr_raw is not None:
        for cid, max_iter, max_depth, lr, l2, loss_fn, use_log in (
            ("b_hgb_log1p_d4", 95, 4, 0.07, 5.0, "squared_error", True),
            ("b_hgb_mse_d4", 95, 4, 0.07, 5.0, "squared_error", False),
            ("b_hgb_mae_d4", 85, 4, 0.07, 0.0, "absolute_error", False),
        ):
            if _remaining_race_s(deadline_mono) <= 0.0:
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
            if _remaining_race_s(deadline_mono) <= 0.0:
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
            blended = blend_bundles(best_single["model_obj"], parent_bundle, alpha, candidate_id=cid)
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
) -> list[dict[str, Any]]:
    t_start = time.perf_counter()
    deadline_mono = _effective_deadline(t_start, cpu_budget_s, deadline_s)
    records: list[dict[str, Any]] = []
    truncated_stages: list[str] = []

    base_bs = int(parent_bundle.base_mlp.meta.get("batch_size", 128))
    c_bs = max(base_bs, 1024) if len(x_train) > 20000 else base_bs
    t_mlp = time.perf_counter()
    mlp_bundle = _continued_mlp_bundle(
        "C", "regression", round_index, parent_bundle, x_train, y_train, epochs=1, lr_mult=0.2, batch_size=c_bs
    )
    mlp_va = mlp_bundle.base_mlp.predict(x_val)
    records.append(
        _make_record(
            "c_mlp_e1",
            "base_mlp",
            {"epochs": 1, "lr_mult": 0.2, "batch_size": c_bs},
            mlp_bundle,
            mlp_va,
            time.perf_counter() - t_mlp,
        )
    )
    mlp_fit_s = round(time.perf_counter() - t_mlp, 4)

    # V16 Stage 1: single shared normalization pass + deferred full-train MLP prediction
    t0 = time.perf_counter()
    transformer = TaskCFeatureTransformer(seed=seed).fit(x_train)
    x_tr_hgb, x_tr_quad = transformer.transform_hgb_and_quad_hi(x_train)
    x_va_hgb, x_va_quad = transformer.transform_hgb_and_quad_hi(x_val)
    feat_time = time.perf_counter() - t0

    comp_va_raw: dict[str, np.ndarray] = {}

    def _fast_c_preds(bundle: HybridBundle) -> np.ndarray:
        out = np.zeros(len(x_val), dtype=np.float64)
        for comp in bundle.components:
            if comp.family == "base_mlp" and comp.mlp_override is None and bundle.base_mlp is mlp_bundle.base_mlp:
                out += comp.weight * mlp_va
            elif comp.transformer is transformer and comp.name in comp_va_raw:
                out += comp.weight * comp_va_raw[comp.name]
            else:
                out += comp.weight * _predict_component(bundle, comp, x_val)
        return np.where(np.isfinite(out), np.maximum(0.0, out), 0.0)

    w_low = np.where(y_train < 105.0, 1.8, 1.0)
    ridge_records: dict[str, dict[str, Any]] = {}
    first_hybrid_s: float | None = None

    # Tier 1: Fast MLP + Ridge hybrids before heavy HGB trees
    for idx_r, (cid, alpha, weights) in enumerate((
        ("c_ridge_quad_a100", 100.0, None),
        ("c_ridge_quad_low", 100.0, w_low),
    )):
        if idx_r > 0 and _remaining_race_s(deadline_mono) <= 0.10:
            truncated_stages.append(cid)
            break
        if _remaining_race_s(deadline_mono) <= 0.0:
            truncated_stages.append(cid)
            break
        t1 = time.perf_counter()
        ridge = Ridge(alpha=alpha, random_state=seed)
        ridge.fit(x_tr_quad, y_train, sample_weight=weights)
        comp = HybridComponent(
            name=cid,
            family="ridge",
            weight=0.90,
            estimator=ridge,
            transformer=transformer,
            transform_mode="quad_hi",
            coef=ridge.coef_.copy(),
            intercept=float(ridge.intercept_),
        )
        comp_va_raw[cid] = np.maximum(0.0, x_va_quad @ comp.coef + float(comp.intercept))
        bundle = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp, 0.90)],
            base_weight=0.10,
            metadata={"alpha": alpha, "n_regimes": transformer.n_regimes_, "base_mlp_weight": 0.10},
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

    # Tier 2 & 3: Prioritize c_hgb_log1p FIRST so strong asymmetric-tail hybrid is scoreable immediately;
    # run c_hgb_mse (d4) and c_hgb_mse_d5 when remaining deadline allows richer balanced & tail ensembles.
    n_iter = 60 if len(x_train) > 50000 else 100
    n_iter_d5 = 80 if len(x_train) > 50000 else 100
    min_leaf = min(80, max(5, len(x_train) // 10))
    min_leaf_d5 = min(60, max(5, len(x_train) // 10))
    est_hgb_s = 0.7 if len(x_train) > 50000 else 0.15
    hgb_records: dict[str, dict[str, Any]] = {}
    for cid, max_it, max_d, lr_h, min_l, l2_r, tmode in (
        ("c_hgb_log1p", n_iter, 4, 0.09, min_leaf, 8.0, "log1p"),
        ("c_hgb_mse", n_iter, 4, 0.09, min_leaf, 8.0, "identity"),
        ("c_hgb_mse_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "identity"),
        ("c_hgb_log1p_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "log1p"),
        ("c_hgb_sqrt_d5", n_iter_d5, 5, 0.08, min_leaf_d5, 6.0, "sqrt"),
    ):
        if _remaining_race_s(deadline_mono) < est_hgb_s:
            truncated_stages.append(cid)
            break
        t1 = time.perf_counter()
        hgb = HistGradientBoostingRegressor(
            max_iter=max_it,
            max_depth=max_d,
            learning_rate=lr_h,
            min_samples_leaf=min_l,
            l2_regularization=l2_r,
            random_state=seed,
        )
        if tmode == "log1p":
            y_fit = np.log1p(y_train)
            family_name = "hgb_log1p"
        elif tmode == "sqrt":
            y_fit = np.sqrt(np.maximum(0.0, y_train))
            family_name = "hgb_sqrt"
        else:
            y_fit = y_train
            family_name = "hgb"
        hgb.fit(x_tr_hgb, y_fit)
        comp = HybridComponent(
            name=cid,
            family=family_name,
            weight=0.75,
            estimator=hgb,
            transformer=transformer,
            target_transform=tmode,
            transform_mode="hgb_hi",
        )
        raw_h = hgb.predict(x_va_hgb)
        if tmode == "log1p":
            comp_va_raw[cid] = np.maximum(0.0, np.expm1(np.clip(raw_h, 0.0, 12.0)))
        elif tmode == "sqrt":
            s_raw = np.maximum(0.0, raw_h)
            comp_va_raw[cid] = s_raw * s_raw
        else:
            comp_va_raw[cid] = raw_h
        bundle = _anchored_bundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=round_index,
            mlp_bundle=mlp_bundle,
            convex_comps=[(comp, 0.75)],
            base_weight=0.25,
            metadata={"max_iter": max_it, "max_depth": max_d, "target_transform": tmode, "base_mlp_weight": 0.25},
        )
        rec = _make_record(
            cid,
            comp.family,
            {"max_iter": max_it, "max_depth": max_d, "target_transform": tmode},
            bundle,
            _fast_c_preds(bundle),
            feat_time + (time.perf_counter() - t1),
        )
        # Keep raw MSE HGBs as ensemble building blocks; expose log1p/sqrt HGB standalone under asymmetric NASA tail risk.
        if tmode in ("log1p", "sqrt"):
            records.append(rec)
            if first_hybrid_s is None:
                first_hybrid_s = round(time.perf_counter() - t_start, 4)
        hgb_records[cid] = rec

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
        )
        records.append(
            _make_record(
                cid,
                "ensemble",
                {"components": [c.name for c in ens_bundle.components]},
                ens_bundle,
                _fast_c_preds(ens_bundle),
                0.002,
            )
        )

    r_std = ridge_records.get("c_ridge_quad_a100")
    h_mse = hgb_records.get("c_hgb_mse")
    h_d5 = hgb_records.get("c_hgb_mse_d5")
    h_log = hgb_records.get("c_hgb_log1p")
    h_log_d5 = hgb_records.get("c_hgb_log1p_d5")
    h_sqrt_d5 = hgb_records.get("c_hgb_sqrt_d5")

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

    # Tier 4 (Deferred): Full-train BaseMLP inference + residual Ridge/HGB only when budget remains
    resid_records: list[dict[str, Any]] = []
    if _remaining_race_s(deadline_mono) > 0.25:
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
    est_parent_resid = 1.8 if len(x_train) > 50_000 else 0.30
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
        hgb_pc.fit(x_tr_hgb, r_parent_c, sample_weight=w_parent_c)
        fit_t_pc = feat_time + (time.perf_counter() - t1)
        va_pc_raw = np.asarray(hgb_pc.predict(x_va_hgb), dtype=np.float64)
        for gamma in (0.35, 0.20):
            cid = f"c_resid_parent_hgb_g{int(round(gamma * 100))}"
            comp_pc = HybridComponent(
                name=cid,
                family="hgb",
                weight=gamma,
                estimator=hgb_pc,
                transformer=transformer,
                target_transform="identity",
                transform_mode="hgb_hi",
                is_residual=True,
            )
            bundle_pc = _parent_residual_bundle(
                parent_bundle,
                [(comp_pc, gamma)],
                family="residual_hgb",
                metadata={"residual_over": "parent_bundle", "gamma": gamma, "max_depth": 3},
            )
            records.append(
                _make_record(
                    cid,
                    "residual_hgb",
                    {"residual_over": "parent_bundle", "gamma": gamma},
                    bundle_pc,
                    np.maximum(0.0, parent_va_c + gamma * va_pc_raw),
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
                blended = blend_bundles(anchor["model_obj"], parent_bundle, alpha, candidate_id=cid)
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

    if dataset_key == "A":
        t_a = time.perf_counter()
        recs = _race_task_a(round_index, parent_bundle, x_tr, y_tr, x_va, y_va, cpu_budget_s, seed)
        if telemetry is not None:
            telemetry.update(
                time_to_first_hybrid_s=round(recs[1]["train_wall_s"], 4) if len(recs) > 1 else None,
                truncated_stages=[],
                race_wall_s=round(time.perf_counter() - t_a, 4),
            )
        return recs
    if dataset_key == "B":
        return _race_task_b(
            round_index, parent_bundle, x_tr, y_tr, x_va, y_va, cpu_budget_s, seed,
            deadline_s=deadline_s, telemetry=telemetry,
        )
    return _race_task_c(
        round_index, parent_bundle, x_tr, y_tr, x_va, y_va, cpu_budget_s, seed,
        deadline_s=deadline_s, telemetry=telemetry,
    )


def bundle_sha256(directory: str | Path, paths: list[str]) -> str:
    """Compute combined deterministic SHA-256 over serialized checkpoint paths."""
    digest = hashlib.sha256()
    base = Path(directory)
    for rel in sorted(paths):
        digest.update(rel.encode("utf-8"))
        digest.update((base / rel).read_bytes())
    return digest.hexdigest()
