"""Fast, stateless feature extraction and training-fit transforms for A/B/C."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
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
    deduplicate_ids: bool = False,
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
    dup_count = 0

    for idx, row in enumerate(_iter_rows(rows_or_path), 1):
        if not isinstance(row, dict) or "id" not in row or "inputs" not in row:
            raise ValueError(f"row {idx}: id and inputs are required")
        sample_id = row["id"]
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"row {idx}: sample ID must be nonempty and unique")
        if sample_id in seen:
            if deduplicate_ids:
                dup_count += 1
                continue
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

    if dup_count:
        print(f"warning: skipped {dup_count} duplicate sample IDs in {dataset_key}", file=sys.stderr)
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
    """SignedLog or Sensor-Z + training-fit StandardScaler for Task A (128 gas sensor features)."""

    def __init__(self, clip_value: float = 15.0, mode: str = "signed_log") -> None:
        mode_str = str(mode)
        if mode_str not in ("signed_log", "sensor_z"):
            raise ValueError(f"unsupported TaskAFeatureTransformer mode: {mode!r}")
        self.clip_value = float(clip_value)
        self.mode = mode_str
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        return state

    @staticmethod
    def signed_log(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    @staticmethod
    def sensor_z(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 128:
            x3 = arr.reshape(-1, 16, 8)
            mean = x3.mean(axis=2, keepdims=True)
            std = x3.std(axis=2, keepdims=True)
            return ((x3 - mean) / (std + 1e-6)).reshape(-1, 128)
        return TaskAFeatureTransformer.signed_log(arr)

    def _base_transform(self, x: np.ndarray) -> np.ndarray:
        if getattr(self, "mode", "signed_log") == "sensor_z":
            return self.sensor_z(x)
        return self.signed_log(x)

    def fit(self, x_train: np.ndarray) -> "TaskAFeatureTransformer":
        x = _validate_matrix(x_train, 128)
        z = self._base_transform(x)
        self.mean_, self.scale_ = _fit_mean_scale(z)
        self.__dict__.pop("_fast_cache", None)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskAFeatureTransformer must be fitted before transform")
        arr = _validate_matrix(x, 128)
        z = (self._base_transform(arr) - self.mean_) / self.scale_
        return np.clip(z, -self.clip_value, self.clip_value)

    def transform_one_list(self, row: list[float]) -> list[float]:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskAFeatureTransformer must be fitted before transform")
        mode = getattr(self, "mode", "signed_log")
        cache = getattr(self, "_fast_cache", None)
        if cache is None:
            cache = (mode, self.mean_.tolist(), self.scale_.tolist(), self.clip_value, -self.clip_value)
            self._fast_cache = cache
        cached_mode, means, scales, hi, lo = cache
        if cached_mode == "sensor_z" and len(row) == 128:
            base: list[float] = []
            for g in range(16):
                offset = g * 8
                c0, c1, c2, c3, c4, c5, c6, c7 = row[offset : offset + 8]
                g_mean = (c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7) / 8.0
                d0 = c0 - g_mean
                d1 = c1 - g_mean
                d2 = c2 - g_mean
                d3 = c3 - g_mean
                d4 = c4 - g_mean
                d5 = c5 - g_mean
                d6 = c6 - g_mean
                d7 = c7 - g_mean
                denom = (
                    math.sqrt((d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7) / 8.0)
                    + 1e-6
                )
                base.extend(
                    (d0 / denom, d1 / denom, d2 / denom, d3 / denom, d4 / denom, d5 / denom, d6 / denom, d7 / denom)
                )
            out: list[float] = []
            for sx, m, s in zip(base, means, scales):
                v = (sx - m) / s
                if v > hi:
                    v = hi
                elif v < lo:
                    v = lo
                out.append(v)
            return out
        out = []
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
    """H/V diff, log1p, log-ratio (102) and V15 dimensionless band-ratio (110) builder for Task B."""

    def __init__(self, clip_value: float = 15.0) -> None:
        self.clip_value = float(clip_value)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.v15_mean_: np.ndarray | None = None
        self.v15_scale_: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        state.pop("_fast_cache_v15", None)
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

    @staticmethod
    def engineer_v15(x: np.ndarray) -> np.ndarray:
        arr = _validate_matrix(x, 34)
        horiz = arr[:, :17]
        vert = arr[:, 17:]
        diff = horiz - vert
        log_abs = np.log1p(np.abs(arr))
        log_ratio = np.log((np.abs(horiz) + 1e-6) / (np.abs(vert) + 1e-6))
        h_bands = horiz[:, :3]
        v_bands = vert[:, :3]
        h_sum = np.maximum(np.sum(h_bands, axis=1, keepdims=True), 1e-8)
        v_sum = np.maximum(np.sum(v_bands, axis=1, keepdims=True), 1e-8)
        h_ratio = h_bands / h_sum
        v_ratio = v_bands / v_sum
        h_b3_b1 = np.log((np.abs(horiz[:, 2:3]) + 1e-6) / (np.abs(horiz[:, 0:1]) + 1e-6))
        v_b3_b1 = np.log((np.abs(vert[:, 2:3]) + 1e-6) / (np.abs(vert[:, 0:1]) + 1e-6))
        return np.hstack((arr, diff, log_abs, log_ratio, h_ratio, v_ratio, h_b3_b1, v_b3_b1))

    def fit(self, x_train: np.ndarray) -> "TaskBFeatureTransformer":
        feats_v15 = self.engineer_v15(x_train)
        self.mean_, self.scale_ = _fit_mean_scale(feats_v15[:, :102])
        self.v15_mean_, self.v15_scale_ = _fit_mean_scale(feats_v15)
        self.__dict__.pop("_fast_cache", None)
        self.__dict__.pop("_fast_cache_v15", None)
        return self

    def transform_raw(self, x: np.ndarray) -> np.ndarray:
        return self.engineer(x)

    def transform_scaled(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_scaled")
        feats = self.engineer(x)
        return np.clip((feats - self.mean_) / self.scale_, -self.clip_value, self.clip_value)

    def transform_v15_raw(self, x: np.ndarray) -> np.ndarray:
        return self.engineer_v15(x)

    def transform_v15_scaled(self, x: np.ndarray) -> np.ndarray:
        if self.v15_mean_ is None or self.v15_scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_v15_scaled")
        feats = self.engineer_v15(x)
        return np.clip((feats - self.v15_mean_) / self.v15_scale_, -self.clip_value, self.clip_value)

    @staticmethod
    def transform_raw_list(row: list[float]) -> list[float]:
        horiz = row[:17]
        vert = row[17:]
        diff = [h - v for h, v in zip(horiz, vert)]
        log_abs = [math.log1p(abs(x)) for x in row]
        log_ratio = [math.log((abs(h) + 1e-6) / (abs(v) + 1e-6)) for h, v in zip(horiz, vert)]
        return [*row, *diff, *log_abs, *log_ratio]

    @staticmethod
    def transform_v15_raw_list(row: list[float]) -> list[float]:
        base = TaskBFeatureTransformer.transform_raw_list(row)
        h0, h1, h2 = row[0], row[1], row[2]
        v0, v1, v2 = row[17], row[18], row[19]
        h_sum = max(h0 + h1 + h2, 1e-8)
        v_sum = max(v0 + v1 + v2, 1e-8)
        h_b3_b1 = math.log((abs(h2) + 1e-6) / (abs(h0) + 1e-6))
        v_b3_b1 = math.log((abs(v2) + 1e-6) / (abs(v0) + 1e-6))
        return [
            *base,
            h0 / h_sum,
            h1 / h_sum,
            h2 / h_sum,
            v0 / v_sum,
            v1 / v_sum,
            v2 / v_sum,
            h_b3_b1,
            v_b3_b1,
        ]

    @staticmethod
    def _scale_clip_list(
        feats: list[float], means: list[float], scales: list[float], hi: float, lo: float
    ) -> list[float]:
        out: list[float] = []
        for f, m, s in zip(feats, means, scales):
            v = (f - m) / s
            if v > hi:
                v = hi
            elif v < lo:
                v = lo
            out.append(v)
        return out

    def transform_scaled_list(self, row: list[float]) -> list[float]:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_scaled")
        cache = getattr(self, "_fast_cache", None)
        if cache is None:
            cache = (self.mean_.tolist(), self.scale_.tolist(), self.clip_value, -self.clip_value)
            self._fast_cache = cache
        means, scales, hi, lo = cache
        return self._scale_clip_list(self.transform_raw_list(row), means, scales, hi, lo)

    def transform_v15_scaled_list(self, row: list[float]) -> list[float]:
        if self.v15_mean_ is None or self.v15_scale_ is None:
            raise ValueError("TaskBFeatureTransformer must be fitted before transform_v15_scaled")
        cache = getattr(self, "_fast_cache_v15", None)
        if cache is None:
            cache = (self.v15_mean_.tolist(), self.v15_scale_.tolist(), self.clip_value, -self.clip_value)
            self._fast_cache_v15 = cache
        means, scales, hi, lo = cache
        return self._scale_clip_list(self.transform_v15_raw_list(row), means, scales, hi, lo)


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
            if len(s_scaled) > 16_384:
                rng = np.random.default_rng(self.seed)
                sample_idx = np.sort(rng.choice(len(s_scaled), size=16_384, replace=False))
                fit_pts = s_scaled[sample_idx]
            else:
                fit_pts = s_scaled
            km = KMeans(n_clusters=max_k, n_init=3, max_iter=100, random_state=self.seed)
            km.fit(fit_pts)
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
        self.__dict__.pop("_fast_cache", None)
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

    @staticmethod
    def _health_indicators(sensors_norm: np.ndarray) -> np.ndarray:
        l2_norm = np.sqrt(np.mean(sensors_norm * sensors_norm, axis=1, keepdims=True))
        abs_s = np.abs(sensors_norm)
        top3_abs_mean = np.mean(np.sort(abs_s, axis=1)[:, -3:], axis=1, keepdims=True)
        max_abs = np.max(abs_s, axis=1, keepdims=True)
        s_mean = np.mean(sensors_norm, axis=1, keepdims=True)
        return np.hstack((l2_norm, top3_abs_mean, max_abs, s_mean))

    def transform_hgb(self, x: np.ndarray) -> np.ndarray:
        """24 regime-normalized features: [sensors_norm(21), settings_scaled(3)]."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, s_clipped))

    def transform_quad(self, x: np.ndarray) -> np.ndarray:
        """45 regime-normalized quadratic features for Ridge."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped))

    def transform_hgb_hi(self, x: np.ndarray) -> np.ndarray:
        """28 regime-normalized features: [sensors_norm(21), settings_scaled(3), hi(4)]."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, s_clipped, self._health_indicators(sensors_norm)))

    def transform_quad_hi(self, x: np.ndarray) -> np.ndarray:
        """49 regime-normalized quadratic + HI features for Ridge."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        return np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped, self._health_indicators(sensors_norm)))

    def transform_hgb_and_quad_hi(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute both 28-dim HGB and 49-dim Ridge matrices in a single normalization pass."""
        sensors_norm, s_clipped = self._normalized_parts(x)
        hi = self._health_indicators(sensors_norm)
        x_hgb = np.hstack((sensors_norm, s_clipped, hi))
        x_quad = np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped, hi))
        return x_hgb, x_quad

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

    @staticmethod
    def _health_indicators_list(sensors_norm: list[float]) -> tuple[float, float, float, float]:
        n = len(sensors_norm)
        sq_sum = 0.0
        s_sum = 0.0
        abs_vals: list[float] = []
        for v in sensors_norm:
            sq_sum += v * v
            s_sum += v
            abs_vals.append(-v if v < 0.0 else v)
        abs_vals.sort()
        l2_norm = math.sqrt(sq_sum / n)
        top3_abs_mean = (abs_vals[-1] + abs_vals[-2] + abs_vals[-3]) / 3.0
        max_abs = abs_vals[-1]
        s_mean = s_sum / n
        return l2_norm, top3_abs_mean, max_abs, s_mean

    def transform_hgb_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *s_clipped]

    def transform_quad_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *(v * v for v in sensors_norm), *s_clipped]

    def transform_hgb_hi_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *s_clipped, *self._health_indicators_list(sensors_norm)]

    def transform_quad_hi_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped = self._fast_one_parts(row)
        return [*sensors_norm, *(v * v for v in sensors_norm), *s_clipped, *self._health_indicators_list(sensors_norm)]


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
