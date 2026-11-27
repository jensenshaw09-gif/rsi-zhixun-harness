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

    def test_v15_transforms_and_scalar_parity(self):
        rng = np.random.default_rng(15)
        x_a = rng.normal(2.0, 1.5, (12, 128))
        ta_z = TaskAFeatureTransformer(mode="sensor_z").fit(x_a)
        mat_z = ta_z.transform(x_a)
        self.assertEqual(mat_z.shape, (12, 128))
        self.assertTrue(np.isfinite(mat_z).all())
        for i in range(len(x_a)):
            np.testing.assert_allclose(ta_z.transform_one_list(x_a[i].tolist()), mat_z[i], atol=1e-12)

        b_rows = _make_dummy_b_rows(20, seed=15)
        x_b, _, _, _ = extract_dataset("B", b_rows)
        tb = TaskBFeatureTransformer().fit(x_b)
        b_raw = tb.transform_v15_raw(x_b)
        b_scaled = tb.transform_v15_scaled(x_b)
        self.assertEqual(b_raw.shape, (20, 110))
        self.assertEqual(b_scaled.shape, (20, 110))
        self.assertTrue(np.isfinite(b_raw).all() and np.isfinite(b_scaled).all())
        for i in range(len(x_b)):
            np.testing.assert_allclose(tb.transform_v15_raw_list(x_b[i].tolist()), b_raw[i], atol=1e-12)
            np.testing.assert_allclose(tb.transform_v15_scaled_list(x_b[i].tolist()), b_scaled[i], atol=1e-12)

        c_rows = _make_dummy_c_rows(40, seed=15, n_regimes=3)
        x_c, _, _, _ = extract_dataset("C", c_rows)
        tc = TaskCFeatureTransformer(seed=42).fit(x_c)
        c_hgb = tc.transform_hgb_hi(x_c)
        c_quad = tc.transform_quad_hi(x_c)
        self.assertEqual(c_hgb.shape, (40, 28))
        self.assertEqual(c_quad.shape, (40, 49))
        self.assertTrue(np.isfinite(c_hgb).all() and np.isfinite(c_quad).all())
        for i in range(len(x_c)):
            np.testing.assert_allclose(tc.transform_hgb_hi_list(x_c[i].tolist()), c_hgb[i], atol=1e-12)
            np.testing.assert_allclose(tc.transform_quad_hi_list(x_c[i].tolist()), c_quad[i], atol=1e-12)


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

    def test_v15_post_refiner_dimless_sqrt_and_batch_one_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Task A: post_refiner roundtrip + blend clearing + predict_one == predict_batch parity
            prev_a = tmp_path / "prev_a"
            prev_a.mkdir()
            _write_dummy_mlp(prev_a / BASE_CHECKPOINT_FILENAME, "A")
            parent_a = load_bundle("A", prev_a)
            tr_a = _make_dummy_a_rows(120, seed=101, classes=CLASSES)
            va_a = _make_dummy_a_rows(30, seed=102, classes=CLASSES)
            x_tr_a, y_tr_a, _, m_tr_a = extract_dataset("A", tr_a)
            x_va_a, y_va_a, _, m_va_a = extract_dataset("A", va_a)
            cands_a = race_candidates("A", 1, parent_a, x_tr_a, y_tr_a, m_tr_a, x_va_a, y_va_a, m_va_a, seed=42)
            cand_ids_a = {c["candidate_id"] for c in cands_a}
            self.assertIn("a_lr_sensor_z_c0.5", cand_ids_a)
            pair_cands = [c for c in cands_a if c["model_obj"].post_refiner is not None]
            self.assertGreaterEqual(len(pair_cands), 1)
            for cand in pair_cands:
                b = cand["model_obj"]
                self.assertFalse(b.is_plain_base_mlp)
                out_dir = tmp_path / f"roundtrip_{cand['candidate_id']}"
                paths = save_bundle(b, out_dir)
                self.assertIn(HYBRID_MODEL_FILENAME, paths)
                reloaded = load_bundle("A", out_dir)
                self.assertIsNotNone(reloaded.post_refiner)
                self.assertEqual(tuple(reloaded.post_refiner["pair"]), tuple(b.post_refiner["pair"]))
                batch_preds = predict_batch(reloaded, x_va_a)
                np.testing.assert_allclose(batch_preds, cand["val_preds"], atol=1e-12)
                for idx in range(len(va_a)):
                    scores = [item["score"] for item in predict_one(reloaded, va_a[idx]["inputs"])["outputs"]]
                    np.testing.assert_allclose(scores, batch_preds[idx], atol=1e-12)
                blended = blend_bundles(reloaded, parent_a, 0.5, candidate_id="blend_clear")
                self.assertIsNone(blended.post_refiner)
                self.assertAlmostEqual(sum(c.weight for c in blended.components if not c.is_residual), 1.0, places=9)

            # Task B: v15_raw/v15_scaled + target_transform="sqrt" roundtrip & parity
            prev_b = tmp_path / "prev_b"
            prev_b.mkdir()
            _write_dummy_mlp(prev_b / BASE_CHECKPOINT_FILENAME, "B")
            parent_b = load_bundle("B", prev_b)
            tr_b = _make_dummy_b_rows(120, seed=201)
            va_b = _make_dummy_b_rows(30, seed=202)
            x_tr_b, y_tr_b, _, m_tr_b = extract_dataset("B", tr_b)
            x_va_b, y_va_b, _, m_va_b = extract_dataset("B", va_b)
            cands_b = race_candidates("B", 1, parent_b, x_tr_b, y_tr_b, m_tr_b, x_va_b, y_va_b, m_va_b, seed=42)
            by_id_b = {c["candidate_id"]: c for c in cands_b}
            self.assertIn("b_dimless_sqrt", by_id_b)
            self.assertIn("b_dimless_ens", by_id_b)
            for cid in ("b_dimless_sqrt", "b_dimless_ens"):
                cand = by_id_b[cid]
                out_dir = tmp_path / f"roundtrip_{cid}"
                save_bundle(cand["model_obj"], out_dir)
                reloaded = load_bundle("B", out_dir)
                batch_preds = predict_batch(reloaded, x_va_b)
                np.testing.assert_allclose(batch_preds, cand["val_preds"], atol=1e-12)
                for idx in range(len(va_b)):
                    one_val = predict_one(reloaded, va_b[idx]["inputs"])["outputs"]["value"]
                    np.testing.assert_allclose(one_val, float(batch_preds[idx]), atol=1e-12)

            # Task C: hgb_hi (28) / quad_hi (49) roundtrip & parity
            prev_c = tmp_path / "prev_c"
            prev_c.mkdir()
            _write_dummy_mlp(prev_c / BASE_CHECKPOINT_FILENAME, "C")
            parent_c = load_bundle("C", prev_c)
            tr_c = _make_dummy_c_rows(120, seed=301, n_regimes=3)
            va_c = _make_dummy_c_rows(30, seed=302, n_regimes=3)
            x_tr_c, y_tr_c, _, m_tr_c = extract_dataset("C", tr_c)
            x_va_c, y_va_c, _, m_va_c = extract_dataset("C", va_c)
            cands_c = race_candidates("C", 1, parent_c, x_tr_c, y_tr_c, m_tr_c, x_va_c, y_va_c, m_va_c, seed=42)
            cand_c = next(c for c in cands_c if c["candidate_id"] == "c_ens_balanced")
            modes = {comp.transform_mode for comp in cand_c["model_obj"].components}
            self.assertIn("hgb_hi", modes)
            self.assertIn("quad_hi", modes)
            out_dir_c = tmp_path / "roundtrip_c_ens"
            save_bundle(cand_c["model_obj"], out_dir_c)
            reloaded_c = load_bundle("C", out_dir_c)
            batch_c = predict_batch(reloaded_c, x_va_c)
            np.testing.assert_allclose(batch_c, cand_c["val_preds"], atol=1e-12)
            for idx in range(len(va_c)):
                one_c = predict_one(reloaded_c, va_c[idx]["inputs"])["outputs"]["value"]
                np.testing.assert_allclose(one_c, float(batch_c[idx]), atol=1e-12)

    def test_v16_stage1_shared_transforms_priority_order_and_blend_trunk_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Shared transform_hgb_and_quad_hi parity + deterministic >16384 KMeans fit
            trf = TaskCFeatureTransformer(seed=7).fit(
                np.random.default_rng(7).normal(size=(17000, 24))
            )
            sample_x = np.random.default_rng(8).normal(size=(64, 24))
            hgb_joint, quad_joint = trf.transform_hgb_and_quad_hi(sample_x)
            np.testing.assert_allclose(hgb_joint, trf.transform_hgb_hi(sample_x), atol=1e-12)
            np.testing.assert_allclose(quad_joint, trf.transform_quad_hi(sample_x), atol=1e-12)

            # 2. Tight deadline keeps C Ridge + log1p HGB + ensemble ahead of MSE HGB & residuals
            prev_c = tmp_path / "prev_c"
            prev_c.mkdir()
            _write_dummy_mlp(prev_c / BASE_CHECKPOINT_FILENAME, "C")
            parent_c = load_bundle("C", prev_c)
            tr_c = _make_dummy_c_rows(120, seed=401, n_regimes=3)
            va_c = _make_dummy_c_rows(30, seed=402, n_regimes=3)
            x_tr_c, y_tr_c, _, m_tr_c = extract_dataset("C", tr_c)
            x_va_c, y_va_c, _, m_va_c = extract_dataset("C", va_c)
            telem_c: dict = {}
            cands_c = race_candidates(
                "C", 1, parent_c, x_tr_c, y_tr_c, m_tr_c, x_va_c, y_va_c, m_va_c,
                cpu_budget_s=4.0, telemetry=telem_c, seed=42,
            )
            cids_c = [c["candidate_id"] for c in cands_c]
            self.assertIn("c_hgb_log1p", cids_c)
            self.assertIn("c_ens_d5_balanced", cids_c)
            self.assertIn("c_ens_d5_logd5", cids_c)
            self.assertLess(cids_c.index("c_ridge_quad_a100"), cids_c.index("c_hgb_log1p"))
            self.assertLess(cids_c.index("c_hgb_log1p"), cids_c.index("c_resid_ridge_quad"))
            self.assertIsNotNone(telem_c.get("time_to_first_hybrid_s"))

            # 3. Task B puts b_dimless_sqrt & b_dimless_ens ahead of legacy Ridge and residuals
            prev_b = tmp_path / "prev_b"
            prev_b.mkdir()
            _write_dummy_mlp(prev_b / BASE_CHECKPOINT_FILENAME, "B")
            parent_b = load_bundle("B", prev_b)
            tr_b = _make_dummy_b_rows(120, seed=501)
            va_b = _make_dummy_b_rows(30, seed=502)
            x_tr_b, y_tr_b, _, m_tr_b = extract_dataset("B", tr_b)
            x_va_b, y_va_b, _, m_va_b = extract_dataset("B", va_b)
            cands_b = race_candidates(
                "B", 1, parent_b, x_tr_b, y_tr_b, m_tr_b, x_va_b, y_va_b, m_va_b,
                cpu_budget_s=4.0, seed=42,
            )
            cids_b = [c["candidate_id"] for c in cands_b]
            self.assertLess(cids_b.index("b_dimless_sqrt"), cids_b.index("b_ridge_unw_a100"))
            self.assertLess(cids_b.index("b_dimless_ens"), cids_b.index("b_resid_ridge_a100"))

            # 4. blend_bundles syncs checkpoint.npz to surviving active base_mlp when pruned (<0.02)
            c_ens = next(c["model_obj"] for c in cands_c if c["candidate_id"] == "c_ens_log_ridge_mlp")
            tiny_blend = blend_bundles(c_ens, parent_c, 0.05, candidate_id="tiny_alpha")
            base_comps = [comp for comp in tiny_blend.components if comp.family == "base_mlp"]
            self.assertEqual(len(base_comps), 1)
            self.assertIsNone(base_comps[0].mlp_override)
            self.assertEqual(
                int(tiny_blend.base_mlp.meta["steps"]),
                int(parent_c.base_mlp.meta["steps"]),
            )
            np.testing.assert_allclose(
                tiny_blend.base_mlp.params["w1"],
                parent_c.base_mlp.params["w1"],
                atol=1e-12,
            )
            c_blend15 = next(c for c in cands_c if c["candidate_id"] == "c_blend_parent_15")
            np.testing.assert_allclose(
                c_blend15["val_preds"],
                predict_batch(c_blend15["model_obj"], x_va_c),
                atol=1e-12,
            )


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
