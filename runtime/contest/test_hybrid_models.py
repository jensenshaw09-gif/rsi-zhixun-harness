"""Comprehensive unit and benchmark tests for hybrid_features and hybrid_models."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_env_key, "1")

import numpy as np

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
if str(_SOURCE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT / "src"))

from trainer_harness.executor.hybrid_features import (  # noqa: E402
    B_CHANNEL_KEYS,
    CLASSES,
    TaskAFeatureTransformer,
    TaskBFeatureTransformer,
    TaskCFeatureTransformer,
    extract_batch,
    extract_dataset,
    extract_one,
    feature_drift_summary,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    BASE_CHECKPOINT_FILENAME,
    HYBRID_MODEL_FILENAME,
    MAX_COMPONENTS,
    blend_bundles,
    bundle_sha256,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)

_BASELINE_ROOT = Path(r"D:\比赛资料\训练包及baseline")


def _make_dummy_a_rows(n: int, seed: int = 1, classes: tuple[str, ...] = CLASSES) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cls_idx = i % len(classes)
        vec = rng.normal(cls_idx * 0.8, 1.0, size=128)
        rows.append(
            {
                "id": f"a_{seed}_{i}",
                "inputs": {"features": vec.tolist()},
                "answer": classes[cls_idx],
            }
        )
    return rows


def _make_dummy_b_rows(n: int, seed: int = 2) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rul = float(max(0, 120 - (i % 121)))
        horiz = {k: float(abs(rng.normal(1.0 + 0.01 * rul, 0.2))) for k in B_CHANNEL_KEYS}
        vert = {k: float(abs(rng.normal(0.8 + 0.008 * rul, 0.2))) for k in B_CHANNEL_KEYS}
        rows.append(
            {
                "id": f"b_{seed}_{i}",
                "inputs": {"features": {"horizontal": horiz, "vertical": vert}},
                "answer": rul,
            }
        )
    return rows


def _make_dummy_c_rows(n: int, seed: int = 3, *, n_regimes: int = 6) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        reg = i % n_regimes
        rul = float(max(0, 200 - (i % 201)))
        settings = [float(reg * 10.0), float(reg * 0.2), float(100.0 - reg * 10.0)]
        sensors = (rng.normal(reg * 5.0 - 0.02 * rul, 0.5, size=21)).tolist()
        rows.append(
            {
                "id": f"c_{seed}_{i}",
                "inputs": {"sensors": sensors, "settings": settings},
                "answer": rul,
            }
        )
    return rows


def _write_dummy_mlp(path: Path, dataset_key: str, seed: int = 42) -> None:
    from trainer_harness.executor.hybrid_models import _FallbackBaseMLP

    dim = {"A": 128, "B": 34, "C": 24}[dataset_key]
    task = "classification" if dataset_key == "A" else "regression"
    classes = list(CLASSES) if dataset_key == "A" else []
    hidden = {"A": 32, "B": 24, "C": 32}[dataset_key]
    output = 6 if dataset_key == "A" else 1
    rng = np.random.default_rng(seed)

    mlp = _FallbackBaseMLP()
    mlp.params = {
        "w1": rng.normal(0.0, 0.05, (dim, hidden)),
        "b1": np.zeros(hidden, dtype=np.float64),
        "w2": rng.normal(0.0, 0.05, (hidden, output)),
        "b2": np.zeros(output, dtype=np.float64),
    }
    mlp.first = {k: np.zeros_like(v) for k, v in mlp.params.items()}
    mlp.second = {k: np.zeros_like(v) for k, v in mlp.params.items()}
    mlp.mean = np.zeros(dim, dtype=np.float64)
    mlp.scale = np.ones(dim, dtype=np.float64)
    if dataset_key == "A":
        paths = [json.dumps([["key", "features"], ["index", i]], separators=(",", ":")) for i in range(128)]
    elif dataset_key == "B":
        paths = [
            json.dumps([["key", "features"], ["key", ch], ["key", k]], separators=(",", ":"))
            for ch in ("horizontal", "vertical")
            for k in B_CHANNEL_KEYS
        ]
    else:
        paths = [
            json.dumps([["key", name], ["index", i]], separators=(",", ":"))
            for name, w in (("sensors", 21), ("settings", 3))
            for i in range(w)
        ]
    mlp.meta = {
        "format": "contest.cpu-mlp.v1",
        "device": "cpu",
        "profile": dataset_key,
        "task": task,
        "paths": paths,
        "classes": classes,
        "hidden": hidden,
        "seed": seed,
        "epochs": 1,
        "steps": 1,
        "learning_rate": 0.003 if dataset_key != "C" else 0.002,
        "batch_size": 128 if dataset_key != "C" else 256,
        "parameter_count": sum(v.size for v in mlp.params.values()),
        "target_mean": 50.0 if task == "regression" else 0.0,
        "target_scale": 25.0 if task == "regression" else 1.0,
    }
    mlp.save(path)


class HybridFeatureTests(unittest.TestCase):
    def test_extract_dataset_matches_official_flatten_and_rejects_bad_inputs(self):
        b_rows = _make_dummy_b_rows(4)
        x_b, y_b, ids_b, meta_b = extract_dataset("B", b_rows)
        self.assertEqual(x_b.shape, (4, 34))
        self.assertEqual(y_b.shape, (4,))
        self.assertEqual(ids_b, [r["id"] for r in b_rows])
        self.assertEqual(meta_b, [None] * 4)

        x1 = extract_one("B", b_rows[0]["inputs"])
        np.testing.assert_allclose(x1[0], x_b[0])
        xb_batch = extract_batch("B", [r["inputs"] for r in b_rows])
        np.testing.assert_allclose(xb_batch, x_b)

        if (_BASELINE_ROOT / "cpu-b-rul-20261110-v1" / "baselines" / "data.py").is_file():
            sys.path.insert(0, str(_BASELINE_ROOT / "cpu-b-rul-20261110-v1"))
            from baselines.data import flatten as official_flatten

            paths, vals = official_flatten(b_rows[0]["inputs"])
            self.assertEqual(len(paths), 34)
            np.testing.assert_allclose(x1[0], vals)

        # Reject forbidden keys, bools, NaN, and duplicate IDs.
        with self.assertRaises(ValueError):
            extract_one("C", {"sensors": [0.0] * 21, "settings": [0.0] * 3, "rul": 10.0})
        with self.assertRaises(ValueError):
            extract_one("A", {"features": [True] + [0.0] * 127})
        with self.assertRaises(ValueError):
            extract_one("A", {"features": [float("nan")] + [0.0] * 127})
        with self.assertRaises(ValueError):
            extract_dataset("A", [b_rows[0], b_rows[0]])  # wrong schema + duplicate id

    def test_transformers_fit_only_on_train_and_handle_c_under_6_regimes(self):
        rng = np.random.default_rng(10)
        x_tr = rng.normal(0.0, 1.0, (50, 128))
        x_va = rng.normal(10.0, 2.0, (20, 128))
        ta = TaskAFeatureTransformer().fit(x_tr)
        mean_before = ta.mean_.copy()
        _ = ta.transform(x_va)
        np.testing.assert_array_equal(ta.mean_, mean_before)

        # Task C with 1 regime (FD001-like) and 3 regimes and tiny N=15.
        for n_rows, n_reg in ((60, 1), (60, 3), (15, 6)):
            rows = _make_dummy_c_rows(n_rows, n_regimes=n_reg)
            x_c, _, _, _ = extract_dataset("C", rows)
            tc = TaskCFeatureTransformer(seed=42).fit(x_c)
            self.assertGreaterEqual(tc.n_regimes_, 1)
            self.assertLessEqual(tc.n_regimes_, 6)
            hgb_feats = tc.transform_hgb(x_c)
            quad_feats = tc.transform_quad(x_c)
            self.assertEqual(hgb_feats.shape, (n_rows, 24))
            self.assertEqual(quad_feats.shape, (n_rows, 45))
            self.assertTrue(np.isfinite(hgb_feats).all())
            self.assertTrue(np.isfinite(quad_feats).all())

        drift = feature_drift_summary(x_tr, x_va)
        self.assertGreater(drift["mean_abs_z_shift"], 1.0)
        self.assertEqual(len(drift["top_shifted_features"]), 3)


class HybridModelTests(unittest.TestCase):
    def test_roundtrip_determinism_statelessness_and_partial_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for ds in ("A", "B", "C"):
                prev_dir = tmp_path / f"prev_{ds}"
                prev_dir.mkdir()
                _write_dummy_mlp(prev_dir / BASE_CHECKPOINT_FILENAME, ds)

                parent_bundle = load_bundle(ds, prev_dir)
                self.assertTrue(parent_bundle.is_plain_base_mlp)

                if ds == "A":
                    # Only 4 classes present in training to test partial class mapping.
                    tr_rows = _make_dummy_a_rows(80, seed=11, classes=CLASSES[:4])
                    va_rows = _make_dummy_a_rows(40, seed=12, classes=CLASSES)
                elif ds == "B":
                    tr_rows = _make_dummy_b_rows(120, seed=21)
                    va_rows = _make_dummy_b_rows(40, seed=22)
                else:
                    tr_rows = _make_dummy_c_rows(120, seed=31, n_regimes=4)
                    va_rows = _make_dummy_c_rows(40, seed=32, n_regimes=4)

                x_tr, y_tr, _, m_tr = extract_dataset(ds, tr_rows)
                x_va, y_va, _, m_va = extract_dataset(ds, va_rows)

                cands1 = race_candidates(ds, 1, parent_bundle, x_tr, y_tr, m_tr, x_va, y_va, m_va, seed=42)
                cands2 = race_candidates(ds, 1, parent_bundle, x_tr, y_tr, m_tr, x_va, y_va, m_va, seed=42)
                self.assertGreaterEqual(len(cands1), 4)

                # Pick a hybrid ensemble candidate if available, else last candidate.
                chosen1 = next((c for c in cands1 if c["family"] == "ensemble"), cands1[0])
                chosen2 = next(c for c in cands2 if c["candidate_id"] == chosen1["candidate_id"])

                dir1 = tmp_path / f"cand1_{ds}"
                dir2 = tmp_path / f"cand2_{ds}"
                paths1 = save_bundle(chosen1["model_obj"], dir1)
                paths2 = save_bundle(chosen2["model_obj"], dir2)
                self.assertEqual(paths1, paths2)
                self.assertIn(BASE_CHECKPOINT_FILENAME, paths1)
                self.assertIn(HYBRID_MODEL_FILENAME, paths1)
                self.assertEqual(bundle_sha256(dir1, paths1), bundle_sha256(dir2, paths2))

                reloaded = load_bundle(ds, dir1)
                batch_preds = predict_batch(reloaded, x_va)
                np.testing.assert_allclose(batch_preds, chosen1["val_preds"], atol=1e-12)

                # Verify calling predict_one before save_bundle preserves identical deterministic bytes.
                _ = predict_one(chosen1["model_obj"], va_rows[0]["inputs"])
                dir3 = tmp_path / f"cand3_{ds}"
                paths3 = save_bundle(chosen1["model_obj"], dir3)
                self.assertEqual(bundle_sha256(dir1, paths1), bundle_sha256(dir3, paths3))

                # Verify 100% per-row stateless predict_one matches batch_preds (atol=1e-12) and SDK shapes.
                for idx in range(len(va_rows)):
                    payload = predict_one(reloaded, va_rows[idx]["inputs"])
                    self.assertEqual(set(payload), {"outputs"})
                    if ds == "A":
                        outputs = payload["outputs"]
                        self.assertEqual(len(outputs), 6)
                        scores = [item["score"] for item in outputs]
                        self.assertAlmostEqual(sum(scores), 1.0, places=12)
                        top = max(scores)
                        self.assertEqual(sum(s == top for s in scores), 1)
                        np.testing.assert_allclose(scores, batch_preds[idx], atol=1e-12)
                    else:
                        val = payload["outputs"]["value"]
                        self.assertTrue(math.isfinite(val) and val >= 0.0)
                        np.testing.assert_allclose(val, float(batch_preds[idx]), atol=1e-12)

                # Verify bounded flat component count under repeated blending.
                b_cur = reloaded
                for r in range(2, 10):
                    b_cur = blend_bundles(reloaded, b_cur, 0.5, candidate_id=f"r{r}")
                    self.assertLessEqual(len(b_cur.components), MAX_COMPONENTS)
                    self.assertAlmostEqual(sum(c.weight for c in b_cur.components), 1.0, places=9)

    def test_real_public_abc_datasets_benchmark(self):
        packs = {
            "A": _BASELINE_ROOT / "cpu-a-guide-20261110-v1",
            "B": _BASELINE_ROOT / "cpu-b-rul-20261110-v1",
            "C": _BASELINE_ROOT / "cpu-c-guide-20261110-v1",
        }
        if not all((p / BASE_CHECKPOINT_FILENAME).is_file() for p in packs.values()):
            self.skipTest("Official baseline packs not present on this machine")

        # Task A public check
        t0 = time.perf_counter()
        x_tr_a, y_tr_a, _, _ = extract_dataset("A", packs["A"] / "public" / "train.jsonl")
        x_va_a, y_va_a, _, _ = extract_dataset("A", packs["A"] / "public" / "validation.jsonl")
        parent_a = load_bundle("A", packs["A"], baseline_dir=packs["A"])
        base_f1 = _macro_f1_np(predict_batch(parent_a, x_va_a), y_va_a)
        cands_a = race_candidates("A", 1, parent_a, x_tr_a, y_tr_a, None, x_va_a, y_va_a, cpu_budget_s=4.0)
        best_a_f1 = max(_macro_f1_np(c["val_preds"], y_va_a) for c in cands_a)
        dt_a = time.perf_counter() - t0
        self.assertGreater(best_a_f1, base_f1 + 0.01)
        self.assertLess(dt_a, 2.0)

        # Task B public check
        t0 = time.perf_counter()
        x_tr_b, y_tr_b, _, _ = extract_dataset("B", packs["B"] / "public" / "train.jsonl")
        x_va_b, y_va_b, _, _ = extract_dataset("B", packs["B"] / "public" / "validation.jsonl")
        parent_b = load_bundle("B", packs["B"], baseline_dir=packs["B"])
        base_rmse_b = float(np.sqrt(np.mean((predict_batch(parent_b, x_va_b) - y_va_b) ** 2)))
        cands_b = race_candidates("B", 1, parent_b, x_tr_b, y_tr_b, None, x_va_b, y_va_b, cpu_budget_s=4.5)
        best_b_rmse = min(float(np.sqrt(np.mean((c["val_preds"] - y_va_b) ** 2))) for c in cands_b)
        dt_b = time.perf_counter() - t0
        self.assertLess(best_b_rmse, base_rmse_b * 0.85)
        self.assertLess(dt_b, 5.0)

        # Task C public check
        t0 = time.perf_counter()
        x_tr_c, y_tr_c, _, _ = extract_dataset("C", packs["C"] / "public" / "train.jsonl")
        x_va_c, y_va_c, _, _ = extract_dataset("C", packs["C"] / "public" / "validation.jsonl")
        parent_c = load_bundle("C", packs["C"], baseline_dir=packs["C"])
        base_pred_c = predict_batch(parent_c, x_va_c)
        base_rmse_c = float(np.sqrt(np.mean((base_pred_c - y_va_c) ** 2)))
        cands_c = race_candidates("C", 1, parent_c, x_tr_c, y_tr_c, None, x_va_c, y_va_c, cpu_budget_s=4.5)
        best_c = min(cands_c, key=lambda c: float(np.sqrt(np.mean((c["val_preds"] - y_va_c) ** 2))))
        best_c_rmse = float(np.sqrt(np.mean((best_c["val_preds"] - y_va_c) ** 2)))
        dt_c = time.perf_counter() - t0
        self.assertLess(best_c_rmse, base_rmse_c * 0.93)
        self.assertLess(dt_c, 8.0)


def _macro_f1_np(probs: np.ndarray, y: np.ndarray) -> float:
    pred = probs.argmax(axis=1)
    scores = []
    for cls in range(6):
        tp = int(np.sum((pred == cls) & (y == cls)))
        denom = int(np.sum(pred == cls) + np.sum(y == cls))
        scores.append(2.0 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


if __name__ == "__main__":
    unittest.main()
