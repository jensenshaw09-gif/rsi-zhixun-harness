"""Fast, stateless feature extraction and training-fit transforms for A/B/C."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import KMeans

CLASSES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}
TASKS = {"A": "classification", "B": "regression", "C": "regression"}
FEATURE_DIMS = {"A": 128, "B": 34, "C": 24}

# Exact lexicographic key order produced by official baselines.data.flatten.
B_CHANNEL_KEYS = (
    "band1_energy_0_2k",
    "band2_energy_2k_6k",
    "band3_energy_6k_12k",
    "crest_factor",
    "dominant_freq",
    "impulse_factor",
    "kurtosis",
    "margin_factor",
    "mean_abs",
    "peak",
    "peak_to_peak",
    "rms",
    "shape_factor",
    "skewness",
    "spectral_centroid",
    "spectral_kurtosis",
    "spectral_rms",
)
_B_CHANNEL_KEY_SET = frozenset(B_CHANNEL_KEYS)
_FORBIDDEN_INPUTS = frozenset(
    {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}
)


def _check_finite_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("model inputs must contain finite numeric features only")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError("model inputs must contain finite numeric features only")
    return fval


def _check_key_allowed(key: Any) -> None:
    if not isinstance(key, str):
        raise ValueError("input keys must be strings")
    if re.sub(r"[^a-z0-9]", "", key.lower()) in _FORBIDDEN_INPUTS:
        raise ValueError("target-derived input field is not allowed")


def _extract_a_row(inputs: Any) -> list[float]:
    if not isinstance(inputs, dict) or len(inputs) != 1 or "features" not in inputs:
        raise ValueError("Task A inputs must have a single 'features' list")
    feats = inputs["features"]
    if not isinstance(feats, list) or len(feats) != 128:
        raise ValueError("Task A inputs['features'] must have length 128")
    return [_check_finite_number(v) for v in feats]


def _extract_b_row(inputs: Any) -> list[float]:
    if not isinstance(inputs, dict) or len(inputs) != 1 or "features" not in inputs:
        raise ValueError("Task B inputs must have a single 'features' object")
    feats = inputs["features"]
    if not isinstance(feats, dict) or set(feats) != {"horizontal", "vertical"}:
        raise ValueError("Task B inputs['features'] must contain horizontal and vertical dicts")
    horiz = feats["horizontal"]
    vert = feats["vertical"]
    if not isinstance(horiz, dict) or not isinstance(vert, dict):
        raise ValueError("Task B horizontal and vertical entries must be dicts")
    if set(horiz) != _B_CHANNEL_KEY_SET or set(vert) != _B_CHANNEL_KEY_SET:
        for key in (*horiz.keys(), *vert.keys()):
            _check_key_allowed(key)
        raise ValueError("Task B feature schema differs from expected 17 H/V keys")
    row = [_check_finite_number(horiz[k]) for k in B_CHANNEL_KEYS]
    row.extend(_check_finite_number(vert[k]) for k in B_CHANNEL_KEYS)
    return row


def _extract_c_row(inputs: Any) -> list[float]:
    if not isinstance(inputs, dict) or set(inputs) != {"sensors", "settings"}:
        if isinstance(inputs, dict):
            for key in inputs:
                _check_key_allowed(key)
        raise ValueError("Task C inputs must contain 'sensors' and 'settings'")
    sensors = inputs["sensors"]
    settings = inputs["settings"]
    if (
        not isinstance(sensors, list)
        or not isinstance(settings, list)
        or len(sensors) != 21
        or len(settings) != 3
    ):
        raise ValueError("Task C expects 21 sensors and 3 settings")
    row = [_check_finite_number(v) for v in sensors]
    row.extend(_check_finite_number(v) for v in settings)
    return row


_ROW_EXTRACTORS = {
    "A": _extract_a_row,
    "B": _extract_b_row,
    "C": _extract_c_row,
}


def extract_one_list(dataset_key: str, inputs: Any) -> list[float]:
    """Validate and extract one input dict into a plain list[float] (zero NumPy overhead)."""
    extractor = _ROW_EXTRACTORS.get(dataset_key)
    if extractor is None:
        raise ValueError(f"unsupported dataset_key: {dataset_key!r}")
    return extractor(inputs)


def extract_one(dataset_key: str, inputs: Any) -> np.ndarray:
    """Validate and extract one input dict into a (1, D) float64 matrix."""
    return np.asarray([extract_one_list(dataset_key, inputs)], dtype=np.float64)


def extract_batch(dataset_key: str, inputs_list: Iterable[Any]) -> np.ndarray:
    """Validate and extract a sequence of input dicts into an (N, D) float64 matrix."""
    extractor = _ROW_EXTRACTORS.get(dataset_key)
    if extractor is None:
        raise ValueError(f"unsupported dataset_key: {dataset_key!r}")
    rows = [extractor(item) for item in inputs_list]
    if not rows:
        raise ValueError("batch cannot be empty")
    return np.asarray(rows, dtype=np.float64)


def _iter_rows(rows_or_path: Iterable[dict[str, Any]] | str | Path) -> Iterable[dict[str, Any]]:
    if isinstance(rows_or_path, (str, Path)):
        path = Path(rows_or_path)
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        for row in rows_or_path:
            yield row


def extract_dataset(
    dataset_key: str,
    rows_or_path: Iterable[dict[str, Any]] | str | Path,
    *,
    require_answer: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, list[str], list[dict[str, Any] | None]]:
    """Fast extraction of (X, y, ids, meta_list) from JSONL rows or path."""
    extractor = _ROW_EXTRACTORS.get(dataset_key)
    if extractor is None:
        raise ValueError(f"unsupported dataset_key: {dataset_key!r}")
    task = TASKS[dataset_key]
    features: list[list[float]] = []
    targets: list[Any] = []
    ids: list[str] = []
    meta_list: list[dict[str, Any] | None] = []
    seen: set[str] = set()

    for idx, row in enumerate(_iter_rows(rows_or_path), 1):
        if not isinstance(row, dict) or "id" not in row or "inputs" not in row:
            raise ValueError(f"row {idx}: id and inputs are required")
        sample_id = row["id"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"row {idx}: sample ID must be nonempty and unique")
        seen.add(sample_id)
        features.append(extractor(row["inputs"]))
        if require_answer:
            if "answer" not in row:
                raise ValueError(f"row {idx}: answer is required")
            answer = row["answer"]
            if task == "classification":
                if not isinstance(answer, str) or answer not in CLASS_TO_INDEX:
                    raise ValueError(f"row {idx}: invalid classification answer {answer!r}")
                targets.append(CLASS_TO_INDEX[answer])
            else:
                val = _check_finite_number(answer)
                if val < 0:
                    raise ValueError(f"row {idx}: RUL must be nonnegative")
                targets.append(val)
        ids.append(sample_id)
        meta = row.get("meta")
        meta_list.append(dict(meta) if isinstance(meta, dict) else None)

    if not ids:
        raise ValueError("dataset is empty")
    x_arr = np.asarray(features, dtype=np.float64)
    if not require_answer:
        return x_arr, None, ids, meta_list
    y_dtype = np.int64 if task == "classification" else np.float64
    return x_arr, np.asarray(targets, dtype=y_dtype), ids, meta_list


def _validate_matrix(x: np.ndarray, expected_dim: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != expected_dim or not len(arr):
        raise ValueError(f"expected non-empty (N, {expected_dim}) matrix, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("input matrix contains non-finite values")
    return arr


def _fit_mean_scale(x: np.ndarray, *, min_scale: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale < min_scale, 1.0, scale)
    return mean, scale


class TaskAFeatureTransformer:
    """SignedLog + training-fit StandardScaler for Task A (128 gas sensor features)."""

    def __init__(self, clip_value: float = 15.0) -> None:
        self.clip_value = float(clip_value)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        return state

    @staticmethod
    def signed_log(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, x_train: np.ndarray) -> "TaskAFeatureTransformer":
        x = _validate_matrix(x_train, 128)
        z = self.signed_log(x)
        self.mean_, self.scale_ = _fit_mean_scale(z)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskAFeatureTransformer must be fitted before transform")
        arr = _validate_matrix(x, 128)
        z = (self.signed_log(arr) - self.mean_) / self.scale_
        return np.clip(z, -self.clip_value, self.clip_value)

    def transform_one_list(self, row: list[float]) -> list[float]:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskAFeatureTransformer must be fitted before transform")
        cache = getattr(self, "_fast_cache", None)
        if cache is None:
            cache = (self.mean_.tolist(), self.scale_.tolist(), self.clip_value, -self.clip_value)
            self._fast_cache = cache
        means, scales, hi, lo = cache
        out: list[float] = []
        for x, m, s in zip(row, means, scales):
            sx = math.log1p(abs(x))
            if x < 0.0:
                sx = -sx
            v = (sx - m) / s
            if v > hi:
                v = hi
            elif v < lo:
                v = lo
            out.append(v)
        return out


class TaskBFeatureTransformer:
    """H/V diff, log1p, and log-ratio feature builder for Task B (34 -> 102 features)."""

    def __init__(self, clip_value: float = 15.0) -> None:
        self.clip_value = float(clip_value)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        return state

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        return state

    @staticmethod
    def engineer(x: np.ndarray) -> np.ndarray:
        arr = _validate_matrix(x, 34)
        horiz = arr[:, :17]
        vert = arr[:, 17:]
        diff = horiz - vert
        log_abs = np.log1p(np.abs(arr))
        log_ratio = np.log((np.abs(horiz) + 1e-6) / (np.abs(vert) + 1e-6))
        return np.hstack((arr, diff, log_abs, log_ratio))

    def fit(self, x_train: np.ndarray) -> "TaskBFeatureTransformer":
        feats = self.engineer(x_train)
        self.mean_, self.scale_ = _fit_mean_scale(feats)
        return self

    def transform_raw(self, x: np.ndarray) -> np.ndarray:
        return self.engineer(x)

    def transform_scaled(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_scaled")
        feats = self.engineer(x)
        return np.clip((feats - self.mean_) / self.scale_, -self.clip_value, self.clip_value)

    @staticmethod
    def transform_raw_list(row: list[float]) -> list[float]:
        horiz = row[:17]
        vert = row[17:]
        diff = [h - v for h, v in zip(horiz, vert)]
        log_abs = [math.log1p(abs(x)) for x in row]
        log_ratio = [math.log((abs(h) + 1e-6) / (abs(v) + 1e-6)) for h, v in zip(horiz, vert)]
        return [*row, *diff, *log_abs, *log_ratio]

    def transform_scaled_list(self, row: list[float]) -> list[float]:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_scaled")
        cache = getattr(self, "_fast_cache", None)
        if cache is None:
            cache = (self.mean_.tolist(), self.scale_.tolist(), self.clip_value, -self.clip_value)
            self._fast_cache = cache
        means, scales, hi, lo = cache
        feats = self.transform_raw_list(row)
        out: list[float] = []
        for f, m, s in zip(feats, means, scales):
            v = (f - m) / s
            if v > hi:
                v = hi
            elif v < lo:
                v = lo
            out.append(v)
        return out


class TaskCFeatureTransformer:
    """Training-fit operating-regime clustering & per-regime normalization for Task C."""

    def __init__(
        self,
        *,
        max_regimes: int = 6,
        shrinkage: float = 5.0,
        clip_value: float = 15.0,
        seed: int = 42,
    ) -> None:
        self.max_regimes = int(max_regimes)
        self.shrinkage = float(shrinkage)
        self.clip_value = float(clip_value)
        self.seed = int(seed)
        self.setting_mean_: np.ndarray | None = None
        self.setting_scale_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.sensor_mean_: np.ndarray | None = None
        self.sensor_scale_: np.ndarray | None = None
        self.n_regimes_: int = 0
        self.regime_counts_: tuple[int, ...] = ()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        return state

    def fit(self, x_train: np.ndarray) -> "TaskCFeatureTransformer":
        arr = _validate_matrix(x_train, 24)
        sensors = arr[:, :21]
        settings = arr[:, 21:]

        self.setting_mean_, self.setting_scale_ = _fit_mean_scale(settings)
        s_scaled = (settings - self.setting_mean_) / self.setting_scale_

        unique_rounded = np.unique(np.round(s_scaled, 1), axis=0)
        max_k = min(self.max_regimes, len(unique_rounded), max(1, len(arr) // 20))

        if max_k <= 1:
            centers = s_scaled.mean(axis=0, keepdims=True)
            routes = np.zeros(len(arr), dtype=np.int64)
        else:
            km = KMeans(n_clusters=max_k, n_init=3, max_iter=100, random_state=self.seed)
            km.fit(s_scaled)
            centers = km.cluster_centers_
            order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
            centers = centers[order]
            routes = self._route_scaled(s_scaled, centers)

        global_mean, global_scale = _fit_mean_scale(sensors, min_scale=1e-6)
        k = len(centers)
        sensor_mean = np.zeros((k, 21), dtype=np.float64)
        sensor_scale = np.ones((k, 21), dtype=np.float64)
        counts: list[int] = []
        for idx in range(k):
            mask = routes == idx
            count = int(np.sum(mask))
            counts.append(count)
            if count == 0:
                sensor_mean[idx] = global_mean
                sensor_scale[idx] = global_scale
            else:
                sub = sensors[mask]
                local_mean = sub.mean(axis=0)
                local_var = sub.var(axis=0)
                weight = count / (count + self.shrinkage)
                sensor_mean[idx] = weight * local_mean + (1.0 - weight) * global_mean
                shrunk_std = np.sqrt(weight * local_var + (1.0 - weight) * (global_scale ** 2))
                sensor_scale[idx] = np.where(shrunk_std < 1e-6, 1.0, shrunk_std)

        self.centers_ = centers
        self.sensor_mean_ = sensor_mean
        self.sensor_scale_ = sensor_scale
        self.n_regimes_ = k
        self.regime_counts_ = tuple(counts)
        return self

    @staticmethod
    def _route_scaled(s_scaled: np.ndarray, centers: np.ndarray) -> np.ndarray:
        if len(centers) == 1:
            return np.zeros(len(s_scaled), dtype=np.int64)
        diff = s_scaled[:, None, :] - centers[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1)

    def _normalized_parts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            self.setting_mean_ is None
            or self.setting_scale_ is None
            or self.centers_ is None
            or self.sensor_mean_ is None
            or self.sensor_scale_ is None
        ):
            raise ValueError("TaskCFeatureTransformer must be fitted before transform")
        arr = _validate_matrix(x, 24)
        s_scaled = (arr[:, 21:] - self.setting_mean_) / self.setting_scale_
        routes = self._route_scaled(s_scaled, self.centers_)
        sensors_norm = (arr[:, :21] - self.sensor_mean_[routes]) / self.sensor_scale_[routes]
        sensors_norm = np.clip(sensors_norm, -self.clip_value, self.clip_value)
        s_clipped = np.clip(s_scaled, -self.clip_value, self.clip_value)
        return sensors_norm, s_clipped

    def transform_hgb(self, x: np.ndarray) -> np.ndarray:
        """24 regime-normalized features: [sensors_norm(21), settings_scaled(3)]."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, s_clipped))

    def transform_quad(self, x: np.ndarray) -> np.ndarray:
        """45 regime-normalized quadratic features for Ridge."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped))

    def _fast_one_parts(self, row: list[float]) -> tuple[list[float], list[float]]:
        if (
            self.setting_mean_ is None
            or self.setting_scale_ is None
            or self.centers_ is None
            or self.sensor_mean_ is None
            or self.sensor_scale_ is None
        ):
            raise ValueError("TaskCFeatureTransformer must be fitted before transform")
        cache = getattr(self, "_fast_cache", None)
        if cache is None:
            cache = (
                self.setting_mean_.tolist(),
                self.setting_scale_.tolist(),
                [c.tolist() for c in self.centers_],
                [m.tolist() for m in self.sensor_mean_],
                [s.tolist() for s in self.sensor_scale_],
                self.clip_value,
                -self.clip_value,
            )
            self._fast_cache = cache
        s_mean, s_scale, centers, sen_means, sen_scales, hi, lo = cache
        s0 = (row[21] - s_mean[0]) / s_scale[0]
        s1 = (row[22] - s_mean[1]) / s_scale[1]
        s2 = (row[23] - s_mean[2]) / s_scale[2]

        best_r = 0
        if len(centers) > 1:
            best_d = math.inf
            for r_idx, c in enumerate(centers):
                d0 = s0 - c[0]
                d1 = s1 - c[1]
                d2 = s2 - c[2]
                dist = d0 * d0 + d1 * d1 + d2 * d2
                if dist < best_d:
                    best_d = dist
                    best_r = r_idx

        m_row = sen_means[best_r]
        s_row = sen_scales[best_r]
        sensors_norm: list[float] = []
        for i in range(21):
            v = (row[i] - m_row[i]) / s_row[i]
            if v > hi:
                v = hi
            elif v < lo:
                v = lo
            sensors_norm.append(v)

        s_clipped: list[float] = []
        for v in (s0, s1, s2):
            if v > hi:
                v = hi
            elif v < lo:
                v = lo
            s_clipped.append(v)
        return sensors_norm, s_clipped

    def transform_hgb_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *s_clipped]

    def transform_quad_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *(v * v for v in sensors_norm), *s_clipped]


def feature_drift_summary(x_train: np.ndarray, x_val: np.ndarray) -> dict[str, Any]:
    """Compute unlabeled standardized input shift statistics between train and val."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_va = np.asarray(x_val, dtype=np.float64)
    if x_tr.ndim != 2 or x_va.ndim != 2 or x_tr.shape[1] != x_va.shape[1] or not len(x_tr) or not len(x_va):
        raise ValueError("incompatible train/val matrices for drift summary")
    mean_tr, scale_tr = _fit_mean_scale(x_tr)
    z_shift = np.abs(x_va.mean(axis=0) - mean_tr) / scale_tr
    top_idx = np.argsort(-z_shift)[:3]
    return {
        "train_rows": int(len(x_tr)),
        "val_rows": int(len(x_va)),
        "mean_abs_z_shift": round(float(np.mean(z_shift)), 4),
        "max_abs_z_shift": round(float(np.max(z_shift)), 4),
        "top_shifted_features": [
            {"index": int(i), "abs_z_shift": round(float(z_shift[i]), 4)} for i in top_idx
        ],
    }
