"""Public executor binding; all execution remains in the owned process runner.

Training requires an ``admission`` snapshot: train_upper,
evaluation_upper, reserve_finalize and remaining are dictionaries of resource
dimensions, with measurement_refs and safety_factor=1.2. Bounds include the
safety factor already. Normal runs require hash-bound measurement references;
explicit development_calibration uses a separate finite development budget.
The caller owns the durable reservation and settlement.
"""
import datetime
import json
import math
import os
from pathlib import Path
from functools import partial
import shutil

from . import prediction, train
from .process import run_process
from .resources import validate_budget
from .checkpoint import sha256


class _Lifecycle:
    def __init__(self, spec, callback):
        self.callback = callback
        self.identity = {k: spec.get(k) for k in ("task_id", "candidate_id", "attempt_id")}
        self.process_terminal = None
        self.callback_errors = []

    def emit(self, event):
        if self.callback:
            try:
                self.callback({**event, **self.identity})
            except Exception as exc:
                self.callback_errors.append(f"{type(exc).__name__}: {exc}")

    def process_event(self, event):
        if event.get("type") in ("end", "failure"):
            self.process_terminal = event
        elif event.get("type") in ("start", "heartbeat"):
            self.emit(event)

    def finish(self, result):
        self.emit({"type": "end" if result["status"] == "completed" else "failure",
                   "status": result["status"], "error": result.get("error"),
                   "resources": result.get("resources"), "process_terminal": self.process_terminal,
                   "callback_errors": list(self.callback_errors),
                   "history": (result.get("artifact_manifest") or {}).get("history")})


def _import_history(spec, result):
    files = result["artifact_manifest"]["files"]
    items = [item for item in files if Path(item["path"]).name == "history.jsonl"]
    if len(items) != 1:
        raise ValueError("missing or ambiguous candidate history")
    item = items[0]
    path = Path(item["path"]).resolve(strict=True)
    if path.parent != Path(result["checkpoint_path"]).resolve(strict=True).parent:
        raise ValueError("history is outside candidate directory")
    if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
        raise ValueError("candidate history hash mismatch")
    def pairs(values):
        record = {}
        for key, value in values:
            if key in record:
                raise ValueError("duplicate history JSON key")
            record[key] = value
        return record
    def reject_constant(value):
        raise ValueError("nonfinite history JSON: " + value)
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line, object_pairs_hook=pairs, parse_constant=reject_constant) for line in stream]
    if len(records) != spec["extra_epochs"]:
        raise ValueError("history epoch count mismatch")
    per_epoch = math.ceil(spec["train_manifest"]["rows"] / spec["batch_size"])
    for index, record in enumerate(records, 1):
        if (not isinstance(record, dict) or record.get("stage_id") != spec["candidate_id"]
            or type(record.get("seed")) is not int or record["seed"] != 42
            or type(record.get("epoch")) is not int or record["epoch"] != result["initial_epochs"] + index
            or type(record.get("step")) is not int or record["step"] != result["initial_steps"] + index * per_epoch
            or isinstance(record.get("loss"), bool) or not isinstance(record.get("loss"), (int, float))
            or not math.isfinite(record["loss"])):
            raise ValueError("candidate history identity or progression mismatch")
    json.dumps(records, allow_nan=False)
    if sha256(path) != item["sha256"]:
        raise ValueError("candidate history changed while importing")
    result["artifact_manifest"]["history"] = {"status": "imported_after_completion", "path": str(path),
                                               "sha256": item["sha256"], "records": records}


def _failure(spec, reason, status="failed"):
    return dict(schema_version=1, status=status, task_id=spec.get("task_id"),
                candidate_id=spec.get("candidate_id"), attempt_id=spec.get("attempt_id"),
                parent_checkpoint_sha256=spec.get("parent_checkpoint_sha256"),
                checkpoint_path=None, checkpoint_sha256=None, initial_epochs=None,
                initial_steps=None, final_epochs=None, final_steps=None,
                artifact_manifest=None, resources=None, error=reason, command=None, exit_code=None)


def _admit(spec):
    validate_budget(spec.get("budget"))
    admission = spec.get("admission")
    if not isinstance(admission, dict) or admission.get("safety_factor") != 1.2:
        raise ValueError("missing measured admission with safety_factor=1.2")
    refs = admission.get("measurement_refs")
    calibration = admission.get("development_calibration") is True
    if not calibration:
        if not isinstance(refs, list) or not refs:
            raise ValueError("measurement_refs required")
        from .checkpoint import sha256
        for ref in refs:
            if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not isinstance(ref.get("sha256"), str):
                raise ValueError("measurement reference must contain path and sha256")
            if sha256(ref["path"]) != ref["sha256"]:
                raise ValueError("measurement reference hash mismatch")
    dims = ("wall_seconds", "cpu_seconds", "memory_bytes", "disk_bytes")
    parts = [admission.get(k) for k in ("train_upper", "evaluation_upper", "reserve_finalize", "remaining")]
    if any(not isinstance(p, dict) for p in parts):
        raise ValueError("incomplete admission bounds")
    for dim in dims:
        vals = [p.get(dim) for p in parts]
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in vals):
            raise ValueError("invalid admission bound: " + dim)
        if sum(vals[:3]) > vals[3] or spec["budget"][dim] > vals[0]:
            raise ValueError("insufficient admission: " + dim)
    deadline = spec.get("deadline_utc")
    if deadline is not None:
        if not isinstance(deadline, str):
            raise ValueError("invalid deadline")
        dt = datetime.datetime.fromisoformat(deadline.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("deadline must have timezone")
        remaining = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if remaining < sum(p["wall_seconds"] for p in parts[:3]):
            raise ValueError("insufficient deadline")


def _runner(argv, cwd, env, budget, output_dir, stdin_path=None, event_callback=None, *, contest_sandbox=False):
    # Both components own output_dir already; the process runner owns a fresh
    # child. Place the training candidate inside it so its bytes are monitored.
    out = Path(output_dir)
    process_dir = out / "process"
    original_destination = None
    if "--stage-id" in argv and "--output" in argv:
        index = argv.index("--output") + 1
        original_destination = Path(argv[index])
        if original_destination != out / "candidate":
            raise ValueError("unexpected trainer output")
        argv[index] = str(process_dir / "candidate")
    process_runner = partial(run_process, contest_sandbox=True) if contest_sandbox else run_process
    result = process_runner(argv, cwd=cwd, env=env, budget=budget,
                         output_dir=str(process_dir), stdin_path=stdin_path,
                         event_callback=event_callback)
    staged = process_dir / "candidate"
    if original_destination is not None and staged.exists():
        if result.get("status") == "completed" and result.get("exit_code") == 0:
            os.replace(staged, original_destination)
        else:
            shutil.rmtree(staged)
    return result


def execute(spec: dict, output_dir: str, event_callback=None) -> dict:
    lifecycle = _Lifecycle(spec, event_callback)
    try:
        _admit(spec)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        result = _failure(spec, str(exc), "budget_exceeded")
        lifecycle.finish(result)
        return result
    return _execute_admitted(spec, output_dir, lifecycle, _runner)


def execute_under_host_limits(spec: dict, output_dir: str) -> dict:
    """Execute in the official SDK sandbox using its own resource authority.

    A fresh submission workspace and a finite supplementary process budget are
    supplied by the SDK adapter. Local replay still requires measured admission.
    """
    validate_budget(spec.get("budget"))
    return _execute_admitted(spec, output_dir, _Lifecycle(spec, None),
                             partial(_runner, contest_sandbox=True))


def _execute_admitted(spec, output_dir, lifecycle, runner):
    out = Path(output_dir).absolute()
    existed = out.exists() or out.is_symlink()
    try:
        result = train.run(spec, output_dir, runner, lifecycle.process_event)
        result["schema_version"] = 1
        if result["status"] == "completed":
            _import_history(spec, result)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        prior = locals().get("result", {})
        result = _failure(spec, f"candidate validation failed: {exc}")
        result.update(resources=prior.get("resources"), command=prior.get("command"),
                      exit_code=prior.get("exit_code"))
    if result["status"] != "completed":
        # Only the fresh directory created by train.run can contain a candidate.
        # Never remove a caller's pre-existing directory on collision.
        candidate = out / "candidate"
        if not existed and candidate.is_dir() and not candidate.is_symlink():
            shutil.rmtree(candidate)
        result.update(checkpoint_path=None, checkpoint_sha256=None, artifact_manifest=None)
    lifecycle.finish(result)
    return result


def predict(spec: dict, output_dir: str, event_callback=None) -> dict:
    spec = dict(spec)
    lifecycle = _Lifecycle(spec, event_callback)
    root = Path(spec.get("source_root", ""))
    pack = root / train.PACKS.get(spec.get("task_id"), "")
    if not (root / "baselines").is_dir() and (pack / "baselines").is_dir():
        spec["source_root"] = str(pack)
    try:
        result = prediction.run(spec, output_dir, _runner, lifecycle.process_event)
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        prior = locals().get("result", {})
        published = prior.get("path")
        if published and Path(published).parent.resolve() == Path(output_dir).resolve():
            Path(published).unlink(missing_ok=True)
        result = {"schema_version": 1, "status": "failed", "path": None, "sha256": None,
                  "rows": None, "checkpoint_sha256": spec.get("checkpoint_sha256"),
                  "dataset_sha256": (spec.get("dataset_manifest") or {}).get("sha256"),
                  "resources": prior.get("resources"), "command": prior.get("command"),
                  "exit_code": prior.get("exit_code"),
                  "error": {"reason": "binding_validation_failed", "detail": str(exc)}}
    lifecycle.finish(result)
    return result
