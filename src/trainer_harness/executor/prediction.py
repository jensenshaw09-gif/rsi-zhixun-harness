"""Run a fixed prediction worker and publish only a complete validated batch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .protocol import _constant, _object, validate_prediction_lines


def _hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run(spec, output_dir, runner, event_callback=None):
    """Return a PredictionManifest, using the injected process runner.

    Dataset rows are official JSONL records with id and inputs. Labels and
    metadata are never sent to the worker. Failed attempts retain diagnostic
    files in their private attempt directory, but publish no prediction path.
    """
    dataset = spec.get("dataset_manifest", {})
    result = {"schema_version": 1, "status": "failed", "path": None, "sha256": None, "rows": None,
              "checkpoint_sha256": spec.get("checkpoint_sha256"),
              "dataset_sha256": dataset.get("sha256"), "resources": None,
              "error": None, "command": None, "exit_code": None}
    try:
        task = spec["task_id"]
        if task not in ("A", "B", "C"):
            raise ValueError("invalid task ID")
        checkpoint = Path(spec["checkpoint_path"]).resolve(strict=True)
        dataset_path = Path(dataset["path"]).resolve(strict=True)
        if _hash(checkpoint) != spec["checkpoint_sha256"]:
            raise ValueError("checkpoint hash mismatch")
        if _hash(dataset_path) != dataset["sha256"]:
            raise ValueError("dataset hash mismatch")
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix="prediction-attempt-", dir=out))
        request_path = attempt / "requests.jsonl"
        expected_ids = []
        seen = set()
        with dataset_path.open(encoding="utf-8") as source, request_path.open("w", encoding="utf-8", newline="\n") as requests:
            for line in source:
                if not line.strip():
                    raise ValueError("blank dataset row")
                row = json.loads(line, object_pairs_hook=_object, parse_constant=_constant)
                if not isinstance(row, dict) or "id" not in row or "inputs" not in row:
                    raise ValueError("invalid dataset row")
                sample_id = row["id"]
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError("invalid or duplicate sample ID")
                seen.add(sample_id)
                request = {"request_seq": len(expected_ids), "sample_id": sample_id, "inputs": row["inputs"]}
                requests.write(_dump(request) + "\n")
                expected_ids.append(sample_id)
        if not expected_ids or type(dataset.get("rows")) is not int or len(expected_ids) != dataset["rows"]:
            raise ValueError("dataset row count mismatch or empty batch")
        if _hash(dataset_path) != dataset["sha256"] or _hash(checkpoint) != spec["checkpoint_sha256"]:
            raise ValueError("input changed during preparation")
        worker = Path(__file__).with_name("predict_worker.py").resolve()
        source_root = str(Path(spec["source_root"]).resolve(strict=True))
        argv = [str(spec["python_executable"]), "-B", str(worker), "--task-id", task,
                "--source-root", source_root, "--checkpoint", str(checkpoint)]
        result["command"] = list(argv)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                   BASELINE_CPU_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        process = runner(argv, cwd=source_root, env=env, budget=spec["budget"],
                         output_dir=str(attempt), stdin_path=str(request_path), event_callback=event_callback)
        result["resources"] = process.get("resources")
        result["exit_code"] = process.get("exit_code")
        if process.get("status") != "completed" or type(process.get("exit_code")) is not int or process["exit_code"] != 0:
            result["error"] = {"reason": "prediction_process_failed", "process_status": process.get("status"),
                               "exit_code": process.get("exit_code"), "detail": process.get("error"),
                               "stdout_path": process.get("stdout_path"), "stderr_path": process.get("stderr_path")}
            return result
        # The runner's output remains diagnostic; rename stays on this filesystem.
        staged = attempt / "validated.tmp"
        with open(process["stdout_path"], "rb") as source, staged.open("xb") as destination:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        with staged.open(encoding="utf-8") as stream:
            count = validate_prediction_lines(task, expected_ids, stream)
        if _hash(checkpoint) != spec["checkpoint_sha256"] or _hash(dataset_path) != dataset["sha256"]:
            raise ValueError("input changed during prediction")
        digest = _hash(staged)
        published = out / ("prediction-" + uuid.uuid4().hex + ".jsonl")
        os.replace(staged, published)
        result.update(status="completed", path=str(published), sha256=digest, rows=count, error=None)
    except Exception as exc:
        result["error"] = {"reason": "prediction_validation_failed", "detail": str(exc)}
    return result


