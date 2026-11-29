"""Fast, stateless feature extraction and training-fit transforms for A/B/C."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable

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
# Scale-invariant / pure dimensionless & spectral shape indices in B_CHANNEL_KEYS:
# crest_factor(3), dominant_freq(4), impulse_factor(5), kurtosis(6), margin_factor(7),
# shape_factor(12), skewness(13), spectral_centroid(14), spectral_kurtosis(15)
B_PURE_DIMLESS_IDX = (3, 4, 5, 6, 7, 12, 13, 14, 15)
B_PURE_DIMLESS_IN_V15_IDX = (
    B_PURE_DIMLESS_IDX
    + tuple(17 + i for i in B_PURE_DIMLESS_IDX)
    + tuple(34 + i for i in B_PURE_DIMLESS_IDX)
    + tuple(range(85, 110))
)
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
        if mode_str not in ("signed_log", "sensor_z", "dual_space"):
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
        mode = getattr(self, "mode", "signed_log")
        if mode == "sensor_z":
            return self.sensor_z(x)
        if mode == "dual_space":
            return np.hstack((self.signed_log(x), self.sensor_z(x)))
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
        if cached_mode in ("sensor_z", "dual_space") and len(row) == 128:
            z_base: list[float] = []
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
                z_base.extend(
                    (d0 / denom, d1 / denom, d2 / denom, d3 / denom, d4 / denom, d5 / denom, d6 / denom, d7 / denom)
                )
            if cached_mode == "dual_space":
                sl_base: list[float] = []
                for x in row:
                    sx = math.log1p(abs(x))
                    sl_base.append(-sx if x < 0.0 else sx)
                base = sl_base + z_base
            else:
                base = z_base
            out: list[float] = []
            for sx, m, s in zip(base, means, scales):
                v = (sx - m) / s
                if v > hi:
                    v = hi
                elif v < lo:
                    v = lo
                out.append(v)
            return out
        if cached_mode == "dual_space":
            sl_base: list[float] = []
            for x in row:
                sx = math.log1p(abs(x))
                sl_base.append(-sx if x < 0.0 else sx)
            base = sl_base + sl_base
            out = []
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

    @staticmethod
    def engineer_pure_dimless(x: np.ndarray) -> np.ndarray:
        """52 scale-invariant morphological/ratio features (no absolute energy/amplitude terms)."""
        arr = _validate_matrix(x, 34)
        horiz = arr[:, :17]
        vert = arr[:, 17:]
        h_pure = horiz[:, B_PURE_DIMLESS_IDX]
        v_pure = vert[:, B_PURE_DIMLESS_IDX]
        diff_pure = h_pure - v_pure
        log_ratio = np.log((np.abs(horiz) + 1e-6) / (np.abs(vert) + 1e-6))
        h_bands = horiz[:, :3]
        v_bands = vert[:, :3]
        h_sum = np.maximum(np.sum(h_bands, axis=1, keepdims=True), 1e-8)
        v_sum = np.maximum(np.sum(v_bands, axis=1, keepdims=True), 1e-8)
        h_ratio = h_bands / h_sum
        v_ratio = v_bands / v_sum
        h_b3_b1 = np.log((np.abs(horiz[:, 2:3]) + 1e-6) / (np.abs(horiz[:, 0:1]) + 1e-6))
        v_b3_b1 = np.log((np.abs(vert[:, 2:3]) + 1e-6) / (np.abs(vert[:, 0:1]) + 1e-6))
        return np.hstack((h_pure, v_pure, diff_pure, log_ratio, h_ratio, v_ratio, h_b3_b1, v_b3_b1))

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

    def transform_pure_dimless(self, x: np.ndarray) -> np.ndarray:
        return self.engineer_pure_dimless(x)

    @staticmethod
    def transform_pure_dimless_list(row: list[float]) -> list[float]:
        horiz = row[:17]
        vert = row[17:]
        h_pure = [horiz[i] for i in B_PURE_DIMLESS_IDX]
        v_pure = [vert[i] for i in B_PURE_DIMLESS_IDX]
        diff_pure = [h - v for h, v in zip(h_pure, v_pure)]
        log_ratio = [math.log((abs(h) + 1e-6) / (abs(v) + 1e-6)) for h, v in zip(horiz, vert)]
        h0, h1, h2 = row[0], row[1], row[2]
        v0, v1, v2 = row[17], row[18], row[19]
        h_sum = max(h0 + h1 + h2, 1e-8)
        v_sum = max(v0 + v1 + v2, 1e-8)
        h_b3_b1 = math.log((abs(h2) + 1e-6) / (abs(h0) + 1e-6))
        v_b3_b1 = math.log((abs(v2) + 1e-6) / (abs(v0) + 1e-6))
        return [
            *h_pure,
            *v_pure,
            *diff_pure,
            *log_ratio,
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
        self.manifold_mean_: np.ndarray | None = None
        self.manifold_basis_: np.ndarray | None = None
        self.manifold_sigma_: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_fast_cache", None)
        state.pop("_fast_manifold_cache", None)
        return state

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> "TaskCFeatureTransformer":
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

        # Fit compact rank-5 healthy-baseline implicit state manifold on regime-normalized sensors.
        sensors_norm = np.clip((sensors - sensor_mean[routes]) / sensor_scale[routes], -self.clip_value, self.clip_value)
        y_arr = np.asarray(y_train, dtype=np.float64) if y_train is not None else None
        if y_arr is not None and len(y_arr) == len(arr) and len(arr) >= 20 and np.isfinite(y_arr).all():
            q70 = float(np.quantile(y_arr, 0.70))
            healthy_mask = y_arr >= q70
            healthy_z = sensors_norm[healthy_mask] if int(np.sum(healthy_mask)) >= 20 else sensors_norm
        else:
            healthy_z = sensors_norm
        m_mean = healthy_z.mean(axis=0)
        z_c = healthy_z - m_mean
        cov = (z_c.T @ z_c) / float(max(1, len(z_c) - 1))
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order_ev = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order_ev], 0.0)
        eigvecs = eigvecs[:, order_ev]
        basis = eigvecs[:, :5].copy()
        if basis.shape[1] < 5:
            basis = np.hstack((basis, np.zeros((21, 5 - basis.shape[1]), dtype=np.float64)))
        for col in range(5):
            idx_max = int(np.argmax(np.abs(basis[:, col])))
            if basis[idx_max, col] < 0.0:
                basis[:, col] *= -1.0
        sigma = np.sqrt(eigvals[:5])
        if len(sigma) < 5:
            sigma = np.pad(sigma, (0, 5 - len(sigma)), constant_values=0.1)
        self.manifold_mean_ = m_mean
        self.manifold_basis_ = basis
        self.manifold_sigma_ = np.maximum(sigma, 0.1)

        self.__dict__.pop("_fast_cache", None)
        self.__dict__.pop("_fast_manifold_cache", None)
        return self

    @staticmethod
    def _route_scaled(s_scaled: np.ndarray, centers: np.ndarray) -> np.ndarray:
        if len(centers) == 1:
            return np.zeros(len(s_scaled), dtype=np.int64)
        diff = s_scaled[:, None, :] - centers[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1)

    def _normalized_parts_with_dist(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        diff = s_scaled[:, None, :] - self.centers_[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        if len(self.centers_) == 1:
            routes = np.zeros(len(s_scaled), dtype=np.int64)
            d_regime = np.sqrt(dist_sq[:, 0])
        else:
            routes = np.argmin(dist_sq, axis=1)
            d_regime = np.sqrt(np.min(dist_sq, axis=1))
        d_regime = np.clip(d_regime, 0.0, 30.0)[:, None]
        sensors_norm = (arr[:, :21] - self.sensor_mean_[routes]) / self.sensor_scale_[routes]
        sensors_norm = np.clip(sensors_norm, -self.clip_value, self.clip_value)
        s_clipped = np.clip(s_scaled, -self.clip_value, self.clip_value)
        return sensors_norm, s_clipped, d_regime

    def _normalized_parts(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sensors_norm, s_clipped, _ = self._normalized_parts_with_dist(x)
        return sensors_norm, s_clipped

    @staticmethod
    def _health_indicators(sensors_norm: np.ndarray) -> np.ndarray:
        l2_norm = np.sqrt(np.mean(sensors_norm * sensors_norm, axis=1, keepdims=True))
        abs_s = np.abs(sensors_norm)
        top3_abs_mean = np.mean(np.sort(abs_s, axis=1)[:, -3:], axis=1, keepdims=True)
        max_abs = np.max(abs_s, axis=1, keepdims=True)
        s_mean = np.mean(sensors_norm, axis=1, keepdims=True)
        return np.hstack((l2_norm, top3_abs_mean, max_abs, s_mean))

    def _manifold_features(self, sensors_norm: np.ndarray, d_regime: np.ndarray) -> np.ndarray:
        m_mean = getattr(self, "manifold_mean_", None)
        basis = getattr(self, "manifold_basis_", None)
        sigma = getattr(self, "manifold_sigma_", None)
        if m_mean is None or basis is None or sigma is None:
            return np.zeros((len(sensors_norm), 7), dtype=np.float64)
        z_c = sensors_norm - m_mean
        t5 = z_c @ basis
        t123 = np.clip(t5[:, :3], -30.0, 30.0)
        recon_err = z_c - (t5 @ basis.T)
        spe_l2 = np.clip(np.sqrt(np.sum(recon_err * recon_err, axis=1, keepdims=True)), 0.0, 50.0)
        spe_max = np.clip(np.max(np.abs(recon_err), axis=1, keepdims=True), 0.0, 30.0)
        scaled_t = t5 / sigma
        hotelling_t2 = np.clip(np.sum(scaled_t * scaled_t, axis=1, keepdims=True), 0.0, 500.0)
        return np.hstack((t123, spe_l2, spe_max, hotelling_t2, d_regime))

    def manifold_signals(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return 1D (spe_l2, d_regime) arrays for piecewise risk calibration."""
        sensors_norm, _, d_regime = self._normalized_parts_with_dist(x)
        mf = self._manifold_features(sensors_norm, d_regime)
        return mf[:, 3].copy(), mf[:, 6].copy()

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

    def transform_hgb_manifold(self, x: np.ndarray) -> np.ndarray:
        """35 regime-normalized + HI + 7-dim implicit state manifold features for HGB."""
        sensors_norm, s_clipped, d_regime = self._normalized_parts_with_dist(x)
        hi = self._health_indicators(sensors_norm)
        mf = self._manifold_features(sensors_norm, d_regime)
        return np.hstack((sensors_norm, s_clipped, hi, mf))

    def transform_quad_manifold(self, x: np.ndarray) -> np.ndarray:
        """56 regime-normalized quadratic + HI + 7-dim implicit state manifold features for Ridge."""
        sensors_norm, s_clipped, d_regime = self._normalized_parts_with_dist(x)
        hi = self._health_indicators(sensors_norm)
        mf = self._manifold_features(sensors_norm, d_regime)
        return np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped, hi, mf))

    def transform_hgb_and_quad_manifold(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute both 35-dim HGB and 56-dim Ridge manifold matrices in a single pass."""
        sensors_norm, s_clipped, d_regime = self._normalized_parts_with_dist(x)
        hi = self._health_indicators(sensors_norm)
        mf = self._manifold_features(sensors_norm, d_regime)
        x_hgb = np.hstack((sensors_norm, s_clipped, hi, mf))
        x_quad = np.hstack((sensors_norm, sensors_norm * sensors_norm, s_clipped, hi, mf))
        return x_hgb, x_quad

    def _fast_one_parts_with_dist(self, row: list[float]) -> tuple[list[float], list[float], float]:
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
        if len(centers) == 1:
            c = centers[0]
            d0 = s0 - c[0]
            d1 = s1 - c[1]
            d2 = s2 - c[2]
            best_d = d0 * d0 + d1 * d1 + d2 * d2
        else:
            best_d = math.inf
            for r_idx, c in enumerate(centers):
                d0 = s0 - c[0]
                d1 = s1 - c[1]
                d2 = s2 - c[2]
                dist = d0 * d0 + d1 * d1 + d2 * d2
                if dist < best_d:
                    best_d = dist
                    best_r = r_idx
        d_regime = math.sqrt(best_d)
        if d_regime > 30.0:
            d_regime = 30.0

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
        return sensors_norm, s_clipped, d_regime

    def _fast_one_parts(self, row: list[float]) -> tuple[list[float], list[float]]:
        sensors_norm, s_clipped, _ = self._fast_one_parts_with_dist(row)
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

    def _manifold_features_list(self, sensors_norm: list[float], d_regime: float) -> list[float]:
        m_mean = getattr(self, "manifold_mean_", None)
        basis = getattr(self, "manifold_basis_", None)
        sigma = getattr(self, "manifold_sigma_", None)
        if m_mean is None or basis is None or sigma is None:
            return [0.0] * 7
        cache = getattr(self, "_fast_manifold_cache", None)
        if cache is None:
            # basis is (21, 5); store cols (5, 21) and rows (21, 5) as plain Python lists
            cols = [[float(basis[i, k]) for i in range(21)] for k in range(5)]
            rows = [[float(basis[i, k]) for k in range(5)] for i in range(21)]
            cache = (m_mean.tolist(), cols, rows, sigma.tolist())
            self._fast_manifold_cache = cache
        mean_list, basis_cols, basis_rows, sig_list = cache
        z_c = [sensors_norm[i] - mean_list[i] for i in range(21)]
        t5 = [sum(z_c[i] * col[i] for i in range(21)) for col in basis_cols]
        t123 = [30.0 if v > 30.0 else (-30.0 if v < -30.0 else v) for v in t5[:3]]
        sq_err = 0.0
        max_err = 0.0
        for i in range(21):
            brow = basis_rows[i]
            rec_i = brow[0] * t5[0] + brow[1] * t5[1] + brow[2] * t5[2] + brow[3] * t5[3] + brow[4] * t5[4]
            e = z_c[i] - rec_i
            sq_err += e * e
            ae = -e if e < 0.0 else e
            if ae > max_err:
                max_err = ae
        spe_l2 = math.sqrt(sq_err)
        if spe_l2 > 50.0:
            spe_l2 = 50.0
        if max_err > 30.0:
            max_err = 30.0
        t2 = 0.0
        for k in range(5):
            r = t5[k] / sig_list[k]
            t2 += r * r
        if t2 > 500.0:
            t2 = 500.0
        return [*t123, spe_l2, max_err, t2, d_regime]

    def manifold_signals_list(self, row: list[float]) -> tuple[float, float]:
        sensors_norm, _, d_regime = self._fast_one_parts_with_dist(row)
        mf = self._manifold_features_list(sensors_norm, d_regime)
        return mf[3], mf[6]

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

    def transform_hgb_manifold_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped, d_regime = self._fast_one_parts_with_dist(row)
        hi = self._health_indicators_list(sensors_norm)
        mf = self._manifold_features_list(sensors_norm, d_regime)
        return [*sensors_norm, *s_clipped, *hi, *mf]

    def transform_quad_manifold_list(self, row: list[float]) -> list[float]:
        sensors_norm, s_clipped, d_regime = self._fast_one_parts_with_dist(row)
        hi = self._health_indicators_list(sensors_norm)
        mf = self._manifold_features_list(sensors_norm, d_regime)
        return [*sensors_norm, *(v * v for v in sensors_norm), *s_clipped, *hi, *mf]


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


def task_a_aligned_shift_transform(
    x_train: np.ndarray,
    x_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit signed_log alignment strictly on x_train for Task A covariate shift estimation."""
    tf = TaskAFeatureTransformer(mode="signed_log").fit(x_train)
    return tf.transform(x_train), tf.transform(x_val)


def unlabeled_covariate_shift(
    x_train: np.ndarray,
    x_val: np.ndarray,
    *,
    seed: int = 42,
    max_dom_rows: int = 2048,
    auc_threshold: float = 0.65,
    z_threshold: float = 0.25,
    clip_bounds: tuple[float, float] = (0.25, 4.0),
    transform_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Estimate unlabeled covariate shift (domain_auc) and bounded density-ratio weights (zero y_val leakage)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    x_tr = np.asarray(x_train, dtype=np.float64)
    x_va = np.asarray(x_val, dtype=np.float64)
    if x_tr.ndim != 2 or x_va.ndim != 2 or x_tr.shape[1] != x_va.shape[1] or not len(x_tr) or not len(x_va):
        raise ValueError("incompatible train/val matrices for covariate shift estimation")
    if transform_fn is not None:
        x_tr, x_va = transform_fn(x_tr, x_va)
        x_tr = np.asarray(x_tr, dtype=np.float64)
        x_va = np.asarray(x_va, dtype=np.float64)

    mean_tr, scale_tr = _fit_mean_scale(x_tr)
    mean_abs_z = float(np.mean(np.abs(x_va.mean(axis=0) - mean_tr) / scale_tr))
    if len(x_tr) < 20 or len(x_va) < 15:
        return {
            "domain_auc": 0.5,
            "mean_abs_z_shift": round(mean_abs_z, 4),
            "triggered": bool(mean_abs_z >= z_threshold),
            "weights": None,
        }

    tr_idx = (
        np.linspace(0, len(x_tr) - 1, max_dom_rows, dtype=np.int64)
        if len(x_tr) > max_dom_rows
        else np.arange(len(x_tr), dtype=np.int64)
    )
    va_idx = (
        np.linspace(0, len(x_va) - 1, max_dom_rows, dtype=np.int64)
        if len(x_va) > max_dom_rows
        else np.arange(len(x_va), dtype=np.int64)
    )
    x_dom_raw = np.vstack((x_tr[tr_idx], x_va[va_idx]))
    y_dom = np.concatenate((np.zeros(len(tr_idx), dtype=np.int64), np.ones(len(va_idx), dtype=np.int64)))
    dom_mean, dom_scale = _fit_mean_scale(x_dom_raw)
    x_dom = np.clip((x_dom_raw - dom_mean) / dom_scale, -10.0, 10.0)

    n_splits = min(3, int(min(len(tr_idx), len(va_idx))))
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_p = np.full(len(y_dom), 0.5, dtype=np.float64)
        for fold_tr, fold_va in skf.split(x_dom, y_dom):
            clf = LogisticRegression(C=0.1, max_iter=120, solver="lbfgs", random_state=seed)
            clf.fit(x_dom[fold_tr], y_dom[fold_tr])
            oof_p[fold_va] = clf.predict_proba(x_dom[fold_va])[:, 1]
        try:
            domain_auc = float(roc_auc_score(y_dom, oof_p))
        except ValueError:
            domain_auc = 0.5
    else:
        domain_auc = 0.5

    triggered = (domain_auc >= auc_threshold) or (mean_abs_z >= z_threshold)
    if not triggered:
        return {
            "domain_auc": round(domain_auc, 4),
            "mean_abs_z_shift": round(mean_abs_z, 4),
            "triggered": False,
            "weights": None,
        }

    clf_full = LogisticRegression(C=0.1, max_iter=150, solver="lbfgs", random_state=seed)
    clf_full.fit(x_dom, y_dom)
    x_tr_s = np.clip((x_tr - dom_mean) / dom_scale, -10.0, 10.0)
    p_va = np.clip(clf_full.predict_proba(x_tr_s)[:, 1], 1e-4, 1.0 - 1e-4)
    prior_ratio = float(len(tr_idx)) / float(max(1, len(va_idx)))
    raw_ratio = (p_va / (1.0 - p_va)) * prior_ratio
    lo_b, hi_b = float(clip_bounds[0]), float(clip_bounds[1])
    weights = np.clip(raw_ratio, lo_b, hi_b)
    w_mean = float(np.mean(weights))
    if w_mean > 0.0 and math.isfinite(w_mean):
        weights = weights / w_mean
    else:
        weights = np.ones(len(x_tr), dtype=np.float64)
    return {
        "domain_auc": round(domain_auc, 4),
        "mean_abs_z_shift": round(mean_abs_z, 4),
        "triggered": True,
        "weights": weights,
    }


def train_only_chronological_shift(
    x_train: np.ndarray,
    *,
    seed: int = 42,
    late_fraction: float = 0.30,
    max_dom_rows: int = 2048,
    auc_threshold: float = 0.60,
    z_threshold: float = 0.20,
    clip_bounds: tuple[float, float] = (0.35, 3.0),
    transform_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Estimate temporal covariate shift strictly within x_train (early vs late split, zero x_val/y_val)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    x_tr = np.asarray(x_train, dtype=np.float64)
    if x_tr.ndim != 2 or not len(x_tr):
        raise ValueError("x_train must be a non-empty 2D matrix")
    n = len(x_tr)
    split_idx = int(round(n * (1.0 - float(late_fraction))))
    if n < 50 or split_idx < 20 or (n - split_idx) < 15:
        return {
            "domain_auc": 0.5,
            "mean_abs_z_shift": 0.0,
            "triggered": False,
            "weights": None,
            "source": "train_only_chronological",
        }

    if transform_fn is not None:
        x_tr_t, _ = transform_fn(x_tr, x_tr[:1])
        x_tr_t = np.asarray(x_tr_t, dtype=np.float64)
    else:
        x_tr_t = x_tr

    x_early = x_tr_t[:split_idx]
    x_late = x_tr_t[split_idx:]
    mean_early, scale_early = _fit_mean_scale(x_early)
    mean_abs_z = float(np.mean(np.abs(x_late.mean(axis=0) - mean_early) / scale_early))

    early_idx = (
        np.linspace(0, len(x_early) - 1, max_dom_rows, dtype=np.int64)
        if len(x_early) > max_dom_rows
        else np.arange(len(x_early), dtype=np.int64)
    )
    late_idx = (
        np.linspace(0, len(x_late) - 1, max_dom_rows, dtype=np.int64)
        if len(x_late) > max_dom_rows
        else np.arange(len(x_late), dtype=np.int64)
    )
    x_dom_raw = np.vstack((x_early[early_idx], x_late[late_idx]))
    y_dom = np.concatenate((np.zeros(len(early_idx), dtype=np.int64), np.ones(len(late_idx), dtype=np.int64)))
    dom_mean, dom_scale = _fit_mean_scale(x_tr_t)
    x_dom = np.clip((x_dom_raw - dom_mean) / dom_scale, -10.0, 10.0)

    n_splits = min(3, int(min(len(early_idx), len(late_idx))))
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_p = np.full(len(y_dom), 0.5, dtype=np.float64)
        for fold_tr, fold_va in skf.split(x_dom, y_dom):
            clf = LogisticRegression(C=0.1, max_iter=120, solver="lbfgs", random_state=seed)
            clf.fit(x_dom[fold_tr], y_dom[fold_tr])
            oof_p[fold_va] = clf.predict_proba(x_dom[fold_va])[:, 1]
        try:
            domain_auc = float(roc_auc_score(y_dom, oof_p))
        except ValueError:
            domain_auc = 0.5
    else:
        domain_auc = 0.5

    triggered = (domain_auc >= auc_threshold) or (mean_abs_z >= z_threshold)
    if not triggered:
        return {
            "domain_auc": round(domain_auc, 4),
            "mean_abs_z_shift": round(mean_abs_z, 4),
            "triggered": False,
            "weights": None,
            "source": "train_only_chronological",
        }

    clf_full = LogisticRegression(C=0.1, max_iter=150, solver="lbfgs", random_state=seed)
    clf_full.fit(x_dom, y_dom)
    x_tr_s = np.clip((x_tr_t - dom_mean) / dom_scale, -10.0, 10.0)
    p_late = np.clip(clf_full.predict_proba(x_tr_s)[:, 1], 1e-4, 1.0 - 1e-4)
    prior_ratio = float(len(early_idx)) / float(max(1, len(late_idx)))
    raw_ratio = (p_late / (1.0 - p_late)) * prior_ratio
    lo_b, hi_b = float(clip_bounds[0]), float(clip_bounds[1])
    weights = np.clip(raw_ratio, lo_b, hi_b)
    w_mean = float(np.mean(weights))
    if w_mean > 0.0 and math.isfinite(w_mean):
        weights = weights / w_mean
    else:
        weights = np.ones(n, dtype=np.float64)
    return {
        "domain_auc": round(domain_auc, 4),
        "mean_abs_z_shift": round(mean_abs_z, 4),
        "triggered": True,
        "weights": weights,
        "source": "train_only_chronological",
    }


def build_pseudo_group_keys(
    task_id: str,
    x_val: np.ndarray,
    y_val: np.ndarray | None = None,
    *,
    seed: int = 42,
    min_group_rows: int = 12,
) -> list[str] | None:
    """Build deterministic metadata-free validation pseudo-groups for ungrouped B/C subgroup gating."""
    if task_id not in ("B", "C"):
        return None
    x_arr = np.asarray(x_val, dtype=np.float64)
    n = len(x_arr)
    if x_arr.ndim != 2 or n < max(30, min_group_rows * 2):
        return None

    if task_id == "C":
        if x_arr.shape[1] != 24 or not np.isfinite(x_arr).all():
            return None
        settings_key = np.round(x_arr[:, 21:], 0)
        _, reg_inv = np.unique(settings_key, axis=0, return_inverse=True)
        if y_val is not None and len(y_val) == n:
            y_arr = np.asarray(y_val, dtype=np.float64)
            is_low = (y_arr < 105.0).astype(np.int64)
            raw_keys = [f"c_r{int(r)}_l{int(l)}" for r, l in zip(reg_inv.tolist(), is_low.tolist(), strict=True)]
        else:
            raw_keys = [f"c_r{int(r)}" for r in reg_inv.tolist()]
        counts: dict[str, int] = {}
        for k in raw_keys:
            counts[k] = counts.get(k, 0) + 1
        keys = [k if counts[k] >= min_group_rows else "c_other" for k in raw_keys]
        valid_counts: dict[str, int] = {}
        for k in keys:
            valid_counts[k] = valid_counts.get(k, 0) + 1
        if valid_counts.get("c_other", 0) < min_group_rows and "c_other" in valid_counts:
            largest = max((k for k in valid_counts if k != "c_other"), key=lambda k: valid_counts[k], default=None)
            if largest is not None:
                keys = [largest if k == "c_other" else k for k in keys]
                valid_counts[largest] += valid_counts.pop("c_other")
        if sum(1 for c in valid_counts.values() if c >= min_group_rows) >= 2:
            return keys
        if y_val is not None and len(y_val) == n:
            y_arr = np.asarray(y_val, dtype=np.float64)
            q33, q67 = float(np.quantile(y_arr, 1.0 / 3.0)), float(np.quantile(y_arr, 2.0 / 3.0))
            if q67 > q33:
                q_keys = [
                    "c_q0" if v <= q33 else ("c_q1" if v <= q67 else "c_q2")
                    for v in y_arr.tolist()
                ]
                q_cnts = {k: q_keys.count(k) for k in set(q_keys)}
                if sum(1 for c in q_cnts.values() if c >= min_group_rows) >= 2:
                    return q_keys
        return None

    # Task B: cluster pure dimensionless morphological features deterministically (no meta)
    if x_arr.shape[1] != 34 or not np.isfinite(x_arr).all():
        return None
    feats = TaskBFeatureTransformer.engineer_pure_dimless(x_arr)
    f_mean, f_scale = _fit_mean_scale(feats)
    feats_s = np.clip((feats - f_mean) / f_scale, -10.0, 10.0)
    n_clusters = 3 if n >= 90 else 2
    if n > 8192:
        fit_idx = np.linspace(0, n - 1, 8192, dtype=np.int64)
        km = KMeans(n_clusters=n_clusters, n_init=3, max_iter=80, random_state=seed).fit(feats_s[fit_idx])
    else:
        km = KMeans(n_clusters=n_clusters, n_init=3, max_iter=80, random_state=seed).fit(feats_s)
    centers = km.cluster_centers_
    order = np.argsort(centers[:, 0])
    remap = np.empty(n_clusters, dtype=np.int64)
    for new_id, old_id in enumerate(order):
        remap[old_id] = new_id
    labels = remap[km.predict(feats_s)]
    cnts = np.bincount(labels, minlength=n_clusters)
    if int(np.sum(cnts >= min_group_rows)) < 2:
        return None
    largest = int(np.argmax(cnts))
    return [f"b_pg{int(lbl if cnts[lbl] >= min_group_rows else largest)}" for lbl in labels.tolist()]
