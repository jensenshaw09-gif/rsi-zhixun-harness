"""Offline SDK smoke with public rows, original checkpoints and a simulated host."""

import argparse
import base64
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tarfile
import tempfile
import threading


PACKS = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1", "C": "cpu-c-guide-20261110-v1"}
RUNTIME = Path(__file__).resolve().parent
SOURCE = RUNTIME.parents[1] / "src"
SDK_HASH = "7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af"
DIAGNOSTIC_HOST_RMSE = 1_000_000.0
LAUNCHER = """
import sys
from pathlib import Path
import contest_submission as submission
import contest_harness.cli as cli
import contest_harness.round as round_module
import contest_harness.predict as predictor

command, baselines, workspace, parent = sys.argv[1:]
submission.BASELINE_ROOT = Path(baselines)
submission.WORKSPACE = Path(workspace)
predictor.model_dir = lambda: Path(parent)
start = round_module.Round.start
def round_start(*args):
    result = start(*args)
    result.parent.root = Path(parent)
    return result
round_module.Round.start = round_start

raise SystemExit(cli.main(['harness.py', command]))
"""


def _rows(path, output, task, per_group, *, include_groups=False):
    groups = Counter()
    first = None
    group_count = 2 if include_groups else 1
    with path.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            row = json.loads(line)
            projected = {name: row[name] for name in ("id", "inputs", "answer")}
            key = "all"
            if include_groups:
                fields = ("bearing",) if task == "B" else ("source_subset", "unit")
                projected["meta"] = {field: row["meta"][field] for field in fields}
                key = tuple(projected["meta"].values())
            if key not in groups and len(groups) == group_count:
                continue
            if per_group is not None and groups[key] == per_group:
                continue
            target.write(json.dumps(projected, ensure_ascii=False) + "\n")
            first = first or projected
            groups[key] += 1
            if per_group is not None and sum(groups.values()) == per_group * group_count:
                break
    assert first is not None
    if include_groups:
        assert len(groups) == group_count and all(count == per_group for count in groups.values())
    return first


def _process(command, baselines, work, parent, env, image, projections=()):
    if image:
        argv = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--cpus", "2",
                "--memory", "4g", "--tmpfs", "/workspace:rw,nosuid,nodev,size=1g,mode=1777"]
        if command == "train":
            argv.extend(["--mount", f"type=bind,source={parent},target=/previous,readonly"])
            for path, name in zip(projections, ("train", "validation")):
                argv.extend(["--mount", f"type=bind,source={path},target=/data/{name}.jsonl,readonly"])
        if command == "predict":
            argv.extend(["--mount", f"type=bind,source={parent},target=/model,readonly",
                         "-e", f"CONTEST_PREDICTION_CONTEXT={env['CONTEST_PREDICTION_CONTEXT']}",
                         "-e", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz"])
        argv.extend([image, "python3", "/app/harness.py", command])
    else:
        argv = [sys.executable, "-u", "-B", "-c", LAUNCHER, command,
                str(baselines), str(work), str(parent)]
    return subprocess.Popen(argv,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", env=env)


def _prediction(baselines, work, root, env, task, expected, row, image, artifact_id):
    context = {"protocol": "contest.predict-context.v1", "dataset_key": task, "task": expected,
               "artifact_id": artifact_id, "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}
    predict_env = dict(env, CONTEST_PREDICTION_CONTEXT=json.dumps(context),
                       CONTEST_ARTIFACT_PATH=str(root / "checkpoint.npz"))
    with _process("predict", baselines, work, root, predict_env, image) as proc:
        responses = queue.Queue()
        def read_replies():
            for line in proc.stdout:
                responses.put(line)
        thread = threading.Thread(target=read_replies, daemon=True)
        thread.start()
        try:
            for _ in range(2):
                request = {"task": expected, "inputs": row["inputs"]}
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
                output = json.loads(responses.get(timeout=15))["outputs"]
                if expected == "classification":
                    assert len(output) == 6
                else:
                    assert output["value"] >= 0
            proc.stdin.close()
            assert proc.wait(timeout=15) == 0, proc.stderr.read()
        finally:
            if proc.poll() is None:
                proc.kill()
            thread.join(timeout=5)


def _verify_diagnostic_training(task, parent, files, training, validation, diagnostic, candidate_id):
    import numpy as np

    report = json.loads(files["training.json"])
    train_rows = len(training.read_bytes().splitlines())
    validation_rows = len(validation.read_bytes().splitlines())
    steps = math.ceil(train_rows / 128)
    assert report["profile"] == task and report["task"] == "regression"
    assert report["batch_size"] == 128 and report["seed"] == 42
    assert report["learning_rate"] == (0.003 if task == "B" else 0.002) * 0.3
    assert report["train_rows"] == train_rows and report["validation_rows"] == validation_rows
    assert report["parent_checkpoint_sha256"] == "sha256:" + hashlib.sha256(parent.read_bytes()).hexdigest()
    assert report["checkpoint_sha256"] == "sha256:" + hashlib.sha256(files["checkpoint.npz"]).hexdigest()
    assert report["final_steps"] == report["initial_steps"] + steps
    assert report["final_epochs"] == report["initial_epochs"] + 1
    assert diagnostic["status"] == "measured"
    assert diagnostic["training_rows"] == train_rows and diagnostic["validation_rows"] == validation_rows
    assert diagnostic["validation_entity_count"] == 0
    assert diagnostic["validation_missing_entity_rows"] == validation_rows
    for field in ("validation_sha256", "parent_checkpoint_sha256", "candidate_checkpoint_sha256"):
        report_field = "checkpoint_sha256" if field == "candidate_checkpoint_sha256" else field
        assert diagnostic[field].removeprefix("sha256:") == report[report_field].removeprefix("sha256:")
    assert diagnostic["parent_steps"] == report["initial_steps"]
    assert diagnostic["candidate_steps"] == report["final_steps"]
    assert diagnostic["candidate_artifact_id"] == candidate_id
    required = ("rmse", "mae" if task == "B" else "positive_error_p95")
    for scope in ("parent_public_metrics", "candidate_public_metrics"):
        assert all(math.isfinite(diagnostic[scope][metric]) and diagnostic[scope][metric] >= 0 for metric in required)
    assert diagnostic["platform_candidate_metrics"]["rmse"] == DIAGNOSTIC_HOST_RMSE
    assert DIAGNOSTIC_HOST_RMSE > diagnostic["parent_public_metrics"]["rmse"]
    if task == "B":
        assert report["target_unit"] == "minutes"
    epoch, = files["history.jsonl"].splitlines()
    history_record = json.loads(epoch)
    assert history_record["epoch"] == report["final_epochs"]
    assert history_record["step"] == report["final_steps"]
    assert math.isfinite(history_record["loss"])
    with np.load(parent, allow_pickle=False) as before, np.load(io.BytesIO(files["checkpoint.npz"]), allow_pickle=False) as after:
        original = json.loads(str(before["metadata"]))
        updated = json.loads(str(after["metadata"]))
        assert updated["batch_size"] == 128 and updated["seed"] == original["seed"] == 42
        assert updated["steps"] == original["steps"] + steps == report["final_steps"]
        assert updated["epochs"] == original["epochs"] + 1 == report["final_epochs"]
        assert updated.get("target_unit") == original.get("target_unit")
        assert all(np.array_equal(before[name], after[name]) for name in ("mean", "scale"))
        for moment in ("adam_first_", "adam_second_"):
            tensors = [name for name in before.files if name.startswith(moment)]
            assert len(tensors) == 4 and all(before[name].shape == after[name].shape for name in tensors)
            assert any(not np.array_equal(before[name], after[name]) for name in tensors)


def _round(host_type, baselines, work, root, env, task, expected, training, validation, image,
           *, round_index, parent_id, history, grouped=False, diagnostic=False):
    checkpoint = root / "checkpoint.npz"
    digest = "sha256:" + hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    artifact = {"checkpoint_paths": [checkpoint.name], "code_paths": [],
                "predict_argv": ["python3", "/app/harness.py", "predict"]}
    metric = "macro_f1" if task == "A" else "rmse"
    start = {"type": "start", "protocol": "contest.harness.workspace.v2", "run_id": "fixture",
             "prompt": "offline smoke host prompt", "prompt_version": "industrial-workspace-flexible-v3",
             "dataset_key": task, "round_index": round_index, "max_output_tokens": 256,
             "model_name": "offline-fixture", "wall_seconds": 90,
             "parent_checkpoint_sha256": digest, "artifacts": [],
             "parent_artifact": {"artifact_id": parent_id, "artifact": artifact,
                                 "files": [{"path": checkpoint.name, "sha256": digest,
                                            "size_bytes": checkpoint.stat().st_size}]},
             "resource_limits": {"artifact_upload_protocol": "chunked-v1"},
             "task_contract": {"task": expected, "metric": metric,
                               "metric_direction": "higher" if task == "A" else "lower",
                               "public_projection": {"train_path": "/data/train.jsonl" if image else str(training),
                                                     "validation_path": "/data/validation.jsonl" if image else str(validation)}}}
    proposal = {"kind": "train", "extra_epochs": 1, "learning_rate_multiplier": 1,
                "batch_size": 64 if task != "C" else 128, "hypothesis": "Offline training fixture",
                "expected_evidence": "Compare official public projections"}
    if diagnostic:
        proposal.update(learning_rate_multiplier=0.3, batch_size=128)
    replies = []
    upload_manifests = []
    uploaded_files = {}
    candidate_requests = []
    candidate_id = f"fixture-{task}-candidate-{round_index}"

    def model(messages, options):
        assert messages[0]["content"].count(start["prompt"]) == 1
        assert options["max_tokens"] == 256
        call_id = f"fixture-{task}-{round_index}-call-{len(replies) + 1}"
        answer = proposal if not replies else {"selection": "candidate"}
        replies.append(call_id)
        return {"request_id": call_id, "choices": [{"message": {"content": json.dumps(answer)}}]}

    class ScoredHost(host_type):
        """Record contestant uploads while the official test host handles acknowledgements."""

        def _serve(self, process):
            reader = process.stdout
            writer = process.stdin

            class RecordingReader:
                def readline(self):
                    text = reader.readline()
                    if text:
                        frame = json.loads(text)
                        if frame["type"] == "upload_begin_request":
                            upload_manifests.append({item["path"]: item for item in frame["files"]})
                        if frame["type"] == "upload_chunk_request":
                            key = (frame["upload_id"], frame["path"])
                            data = uploaded_files.setdefault(key, bytearray())
                            assert frame["offset"] == len(data)
                            data.extend(base64.b64decode(frame["data_base64"], validate=True))
                        if frame["type"] == "candidate_request":
                            candidate_requests.append(frame)
                    return text

            class ScoredWriter:
                def write(self, text):
                    frame = json.loads(text)
                    if frame.get("type") == "candidate_response":
                        frame["artifact_id"] = candidate_id
                        measurement = 0.7256 if task == "A" else DIAGNOSTIC_HOST_RMSE if diagnostic else 0.0
                        frame["summary"] = {"metrics": {metric: measurement}}
                        text = json.dumps(frame) + "\n"
                    return writer.write(text)

                def __getattr__(self, name):
                    return getattr(writer, name)

            process.stdout = RecordingReader()
            process.stdin = ScoredWriter()
            try:
                super()._serve(process)
            finally:
                process.stdout = reader
                process.stdin = writer

    host = ScoredHost(start, model, history=history)
    with _process("train", baselines, work, root, env, image, (training, validation)) as proc:
        thread = host.serve(proc)
        try:
            exit_code = proc.wait(timeout=100)
            diagnostics = proc.stderr.read()
            thread.join(timeout=5)
            assert not thread.is_alive()
            assert exit_code == 0 and not host.failure, (host.failure, diagnostics)
            assert host.record["history_ids"] == [record["id"] for record in history]
            assert host.record["model_call_ids"] == replies
        finally:
            if proc.poll() is None:
                proc.kill()
                thread.join(timeout=5)

    selected = host.record["selected_artifact_id"]
    reason = host.record["reason"]
    assert selected in (parent_id, candidate_id)
    if task == "A" and round_index == 1:
        assert selected == candidate_id and len(replies) == 2, reason
    if diagnostic:
        assert selected == parent_id and len(replies) == 1 and len(candidate_requests) == 1, reason
    elif task != "A" and not grouped:
        assert selected == parent_id and len(replies) == 1 and not candidate_requests and not upload_manifests, reason
        assert host.record["configuration"]["diagnostic"]["status"] == "outside_probe_round", reason
    else:
        assert candidate_requests or "公开验证保护门" in reason, (reason, diagnostics)
        assert "diagnostic" not in host.record["configuration"]

    measured_candidate = None
    if candidate_requests:
        assert len(candidate_requests) == len(upload_manifests) == 1
        request = candidate_requests[0]
        assert request["parent_artifact_id"] == parent_id and request["parent_checkpoint_sha256"] == digest
        assert request["artifact"] == artifact
        files = {}
        for name, manifest in upload_manifests[0].items():
            content = bytes(uploaded_files[(request["upload_id"], name)])
            assert len(content) == manifest["size_bytes"]
            assert hashlib.sha256(content).hexdigest() == manifest["sha256"].removeprefix("sha256:")
            files[name] = content
        assert files[checkpoint.name] != checkpoint.read_bytes()
        if diagnostic:
            assert set(files) == {"checkpoint.npz", "training.json", "history.jsonl"}
            _verify_diagnostic_training(task, checkpoint, files, training, validation,
                                        host.record["configuration"]["diagnostic"], candidate_id)
            measured_candidate = work / candidate_id
            measured_candidate.mkdir()
            (measured_candidate / checkpoint.name).write_bytes(files[checkpoint.name])
        if selected == candidate_id:
            root = work / candidate_id
            root.mkdir()
            (root / checkpoint.name).write_bytes(files[checkpoint.name])
    else:
        assert selected == parent_id
    return host.record, root, measured_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-archive", required=True, type=Path)
    parser.add_argument("--baseline-source", required=True, type=Path)
    parser.add_argument("--public-fixtures", required=True, type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--docker-image", help="run the contestant subprocesses inside a local image")
    args = parser.parse_args()
    assert hashlib.sha256(args.sdk_archive.read_bytes()).hexdigest() == SDK_HASH
    with tempfile.TemporaryDirectory(prefix="contest-sdk-test-", dir=args.work_dir) as temp:
        work = Path(temp).resolve()
        with tarfile.open(args.sdk_archive) as archive:
            archive.extractall(work, filter="data")
        sdk = work / "contest-harness-sdk-1.0.4"
        sys.path.insert(0, str(sdk))
        from tests.support import Host
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (RUNTIME, SOURCE, sdk))),
                   PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BASELINE_CPU_THREADS="1")
        unit = subprocess.run([sys.executable, "-B", "-m", "unittest", "tests.test_sdk",
                               "tests.test_contract_regressions", "tests.test_transport_regressions"],
                              cwd=sdk, env=env, check=True, capture_output=True, text=True)
        print(unit.stderr.strip())
        baselines = args.baseline_source.resolve()
        with _process("describe", baselines, work, work, env, args.docker_image) as process:
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, stderr
            description = json.loads(stdout)
            assert description["protocol"] == "contest.harness.workspace.v2"
            assert description["model_access"] == "host_gateway_rpc"
            assert description["sdk_version"] == "1.0.4"
            assert description["tasks"] == ["classification", "regression"]
            print(json.dumps(description))
        for task, name in PACKS.items():
            root = (args.public_fixtures / name).resolve()
            training, validation = work / f"{task}-train.jsonl", work / f"{task}-validation.jsonl"
            per_group = None if task == "A" else 32
            _rows(root / "public" / "train.jsonl", training, task, per_group)
            example = _rows(root / "public" / "validation.jsonl", validation, task, per_group)
            expected = "classification" if task == "A" else "regression"
            parent_id = f"fixture-{task}-baseline"
            _prediction(baselines, work, root, env, task, expected, example, args.docker_image, parent_id)
            first, parent, measured = _round(Host, baselines, work, root, env, task, expected, training, validation,
                                             args.docker_image, round_index=1, parent_id=parent_id, history=[],
                                             diagnostic=task != "A")
            print(f"{task} round 1: streamed prediction and acknowledged {first['selected_artifact_id']}: {first['reason']}")
            if measured is not None:
                _prediction(baselines, work, measured, env, task, expected, example, args.docker_image, measured.name)
            history = [dict(first, id=f"fixture-{task}-history-1")]
            second, selected, _ = _round(Host, baselines, work, parent, env, task, expected, training, validation,
                                         args.docker_image, round_index=2, parent_id=first["selected_artifact_id"],
                                         history=history)
            _prediction(baselines, work, selected, env, task, expected, example, args.docker_image,
                        second["selected_artifact_id"])
            print(f"{task} round 2: acknowledged {second['selected_artifact_id']} and streamed selected prediction: {second['reason']}")
            if task != "A":
                validation = work / f"{task}-grouped-validation.jsonl"
                _rows(root / "public" / "validation.jsonl", validation, task, 32, include_groups=True)
                third, selected, _ = _round(Host, baselines, work, selected, env, task, expected, training, validation,
                                            args.docker_image, round_index=3, parent_id=second["selected_artifact_id"],
                                            history=[*history, dict(second, id=f"fixture-{task}-history-2")], grouped=True)
                _prediction(baselines, work, selected, env, task, expected, example, args.docker_image,
                            third["selected_artifact_id"])
                print(f"{task} round 3: acknowledged {third['selected_artifact_id']} using genuine public groups: {third['reason']}")


if __name__ == "__main__":
    main()
