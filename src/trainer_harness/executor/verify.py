"""Focused local integration: python -m trainer_harness.executor.verify OUTPUT_DIR.

Calibration bounds are deliberately local test budgets, not official limits.
Writes only below the specified fresh output directory.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from . import api
from .api import execute, predict
from .checkpoint import BASELINES, sha256
from .train import PACKS


def manifest(path):
    return {"path": str(path), "sha256": sha256(path), "rows": sum(1 for _ in path.open("rb"))}


def lifecycle(events, process):
    kinds = [event["type"] for event in events]
    assert kinds[0] == "start" and kinds[-1] == "end", kinds
    assert kinds.count("start") == 1 and kinds.count("end") == 1
    assert all(kind in ("start", "heartbeat", "end") for kind in kinds)
    assert process["status"] == "completed" and process["exit_code"] == 0
    assert events[0]["command"] == process["command"]
    assert events[-1]["status"] == "completed"
    cleanup = process["resources"]["cleanup"]
    assert not cleanup["remaining_owned"] and cleanup["job_active_processes"] == 0


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m trainer_harness.executor.verify OUTPUT_DIR")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(r"D:\比赛资料\训练包及baseline")
    budget = dict(wall_seconds=30, cpu_seconds=20, memory_bytes=500000000, disk_bytes=20000000)
    admission = {"train_upper": budget, "evaluation_upper": dict(wall_seconds=5, cpu_seconds=5, memory_bytes=100000000, disk_bytes=1000000),
                 "reserve_finalize": dict(wall_seconds=5, cpu_seconds=5, memory_bytes=100000000, disk_bytes=1000000),
                 "remaining": dict(wall_seconds=40, cpu_seconds=30, memory_bytes=700000000, disk_bytes=22000000),
                 "measurement_refs": [], "development_calibration": True, "safety_factor": 1.2}
    evidence = {"schema_version": 1, "kind": "local bounded development integration", "tasks": {},
                "limits": ["test admission bounds are finite development limits, not measured formal bounds", "replay E only; initial checkpoints saw public training data", "external SDK, cloud SwanLab, Linux container and formal CPU/memory quotas unverified"]}
    observed_processes = []
    actual_runner = api.run_process
    def capture_process(*args, **kwargs):
        result = actual_runner(*args, **kwargs)
        observed_processes.append(result)
        return result
    api.run_process = capture_process
    for task, name in PACKS.items():
        pack = root / name
        parent = pack / "checkpoint.npz"
        assert sha256(parent) == BASELINES[task]
        files = {}
        for key, source, count in (("train", "train.jsonl", 32), ("selection", "validation.jsonl", 3)):
            path = out / (task + "-" + key + ".jsonl")
            with (pack / "public" / source).open("rb") as src, path.open("wb") as dst:
                for _ in range(count):
                    dst.write(next(src))
            files[key] = manifest(path)
        spec = dict(schema_version=1, task_id=task, round_id=1, candidate_id="binding-" + task,
                    attempt_id="1", source_root=str(root), python_executable=sys.executable,
                    parent_checkpoint=str(parent), parent_checkpoint_sha256=BASELINES[task], from_baseline=True,
                    train_manifest=files["train"], selection_manifest=files["selection"], learning_rate_multiplier=0.3,
                    extra_epochs=1, batch_size=256 if task == "C" else 128, budget=budget,
                    deadline_utc=None, admission=admission)
        if task == "A":
            bad = dict(admission, train_upper=dict(budget, wall_seconds=50),
                       evaluation_upper=dict(admission["evaluation_upper"], wall_seconds=5),
                       reserve_finalize=dict(admission["reserve_finalize"], wall_seconds=15),
                       remaining=dict(admission["remaining"], wall_seconds=60))
            rejected_events = []
            rejected_path = out / "rejected"
            rejected = execute(dict(spec, admission=bad), str(rejected_path), rejected_events.append)
            assert rejected["status"] == "budget_exceeded" and not rejected_path.exists()
            assert execute(dict(spec, admission=None), str(out / "no-estimate"))["status"] == "budget_exceeded"
            evidence["admission_rejection"] = {"required_wall_seconds": 70, "remaining_wall_seconds": 60, "result": rejected, "events": rejected_events}
            tiny = dict(budget, wall_seconds=0.001)
            timed = execute(dict(spec, budget=tiny), str(out / "timed-out"))
            assert timed["status"] == "budget_exceeded" and timed["checkpoint_path"] is None, timed
            assert not (out / "timed-out" / "candidate").exists() and sha256(parent) == BASELINES[task]
            evidence["failure_cleanup"] = timed
        events = []
        result = execute(spec, str(out / (task + "-attempt")), events.append)
        assert result["status"] == "completed", result
        train_process = observed_processes[-1]
        lifecycle(events, train_process)
        assert result["final_epochs"] == result["initial_epochs"] + 1
        assert result["final_steps"] == result["initial_steps"] + 1
        assert len(result["artifact_manifest"]["files"]) == 3
        for item in result["artifact_manifest"]["files"]:
            artifact = Path(item["path"])
            assert artifact.stat().st_size == item["bytes"] and sha256(artifact) == item["sha256"]
        history_path = Path(result["checkpoint_path"]).parent / "history.jsonl"
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
        assert len(history) == 1 and history[0]["stage_id"] == spec["candidate_id"]
        assert history[0]["seed"] == 42 and history[0]["epoch"] == result["final_epochs"]
        assert history[0]["step"] == result["final_steps"] and math.isfinite(history[0]["loss"])
        assert result["artifact_manifest"]["history"]["status"] == "imported_after_completion"
        assert result["artifact_manifest"]["history"]["records"] == history
        assert events[-1]["history"]["records"] == history
        assert sha256(parent) == BASELINES[task]
        pspec = dict(task_id=task, source_root=str(root), python_executable=sys.executable,
                     checkpoint_path=result["checkpoint_path"], checkpoint_sha256=result["checkpoint_sha256"],
                     dataset_manifest=files["selection"], budget=budget)
        pevents = []
        predicted = predict(pspec, str(out / (task + "-prediction")), pevents.append)
        assert predicted["status"] == "completed", predicted
        prediction_process = observed_processes[-1]
        lifecycle(pevents, prediction_process)
        assert sha256(predicted["path"]) == predicted["sha256"]
        rows = [json.loads(x) for x in Path(files["selection"]["path"]).read_text(encoding="utf-8").splitlines()]
        predictions = [json.loads(x) for x in Path(predicted["path"]).read_text(encoding="utf-8").splitlines()]
        official = "".join(json.dumps({"task": "classification" if task == "A" else "regression", "inputs": x["inputs"]}, ensure_ascii=False) + "\n" for x in rows)
        cli = subprocess.run([sys.executable, "-B", "-m", "baselines.predict", "--checkpoint", result["checkpoint_path"]], cwd=pack,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                             input=official.encode("utf-8"), capture_output=True, timeout=20)
        assert cli.returncode == 0, cli.stderr
        assert [p["payload"] for p in predictions] == [json.loads(x) for x in cli.stdout.splitlines()]
        assert [p["sample_id"] for p in predictions] == [r["id"] for r in rows]
        if task == "A":
            correct = sum(max(p["payload"]["outputs"], key=lambda x: x["score"])["label"] == r["answer"] for r, p in zip(rows, predictions))
            metric = {"accuracy": correct / len(rows)}
        else:
            errors = [p["payload"]["outputs"]["value"] - r["answer"] for r, p in zip(rows, predictions)]
            metric = {"rmse": math.sqrt(sum(e * e for e in errors) / len(errors)), "mae": sum(abs(e) for e in errors) / len(errors)}
        evidence["tasks"][task] = {"train_manifest": files["train"], "selection_manifest": files["selection"],
            "train": result, "prediction": predicted, "train_events": events, "prediction_events": pevents,
            "train_process": train_process, "prediction_process": prediction_process, "history": history,
            "official_command": [sys.executable, "-B", "-m", "baselines.predict", "--checkpoint", result["checkpoint_path"]],
            "official_exit": cli.returncode, "official_payload_equal": True,
            "metrics_state": {"status": "fixture_only", "reason": "three-row fixture; full evaluation and gate owned by JOIN", "rows": len(rows), "values": metric}}
    evidence["source_sha256"] = {x: sha256(Path(__file__).with_name(x)) for x in ("api.py", "train.py", "prediction.py", "process.py", "checkpoint.py")}
    path = out / "evidence.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(json.dumps({"evidence": str(path), "sha256": sha256(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
