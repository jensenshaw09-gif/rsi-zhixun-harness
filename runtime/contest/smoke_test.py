"""Offline SDK smoke with public rows, original checkpoints and a simulated host."""

import argparse
from collections import Counter
import hashlib
import json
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

train_candidate = submission._train_candidate
def record_training(*args):
    result = train_candidate(*args)
    print('SMOKE_TRAIN_STATUS=' + (result['status'] if result else 'not_started'), file=sys.stderr)
    return result
submission._train_candidate = record_training
raise SystemExit(cli.main(['harness.py', command]))
"""


def _rows(path, output, task, per_group):
    groups = Counter()
    first = None
    with path.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            row = json.loads(line)
            key = row["answer"] if task == "A" else "regression"
            if per_group is not None and groups[key] == per_group:
                continue
            projected = {name: row[name] for name in ("id", "inputs", "answer")}
            target.write(json.dumps(projected, ensure_ascii=False) + "\n")
            first = first or projected
            groups[key] += 1
            if per_group is not None and sum(groups.values()) == per_group * (6 if task == "A" else 1):
                break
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


def _prediction(baselines, work, root, env, task, expected, row, image):
    context = {"protocol": "contest.predict-context.v1", "dataset_key": task, "task": expected,
               "artifact_id": "fixture-parent", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}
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


def _round(host_type, baselines, work, root, env, task, expected, training, validation, image):
    checkpoint = root / "checkpoint.npz"
    digest = "sha256:" + hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    artifact = {"checkpoint_paths": [checkpoint.name], "code_paths": [],
                "predict_argv": ["python3", "/app/harness.py", "predict"]}
    start = {"type": "start", "protocol": "contest.harness.workspace.v2", "run_id": "fixture",
             "prompt": "offline smoke host prompt", "prompt_version": "industrial-workspace-flexible-v3",
             "dataset_key": task, "round_index": 1, "max_output_tokens": 256,
             "model_name": "offline-fixture", "wall_seconds": 90,
             "parent_checkpoint_sha256": digest, "artifacts": [],
             "parent_artifact": {"artifact_id": "fixture-parent", "artifact": artifact,
                                 "files": [{"path": checkpoint.name, "sha256": digest,
                                            "size_bytes": checkpoint.stat().st_size}]},
             "resource_limits": {"artifact_upload_protocol": "chunked-v1"},
             "task_contract": {"task": expected, "metric": "macro_f1" if task == "A" else "rmse",
                               "metric_direction": "higher" if task == "A" else "lower",
                               "public_projection": {"train_path": "/data/train.jsonl" if image else str(training),
                                                     "validation_path": "/data/validation.jsonl" if image else str(validation)}}}
    proposal = {"kind": "train", "extra_epochs": 1, "learning_rate_multiplier": 1,
                "batch_size": 64 if task != "C" else 128, "hypothesis": "Offline training fixture",
                "expected_evidence": "Compare official public projections"}
    replies = []
    def model(messages, options):
        assert messages[0]["content"].count(start["prompt"]) == 1
        assert options["max_tokens"] == 256
        call_id = f"fixture-call-{len(replies) + 1}"
        answer = proposal if not replies else {"selection": "candidate"}
        replies.append(call_id)
        return {"request_id": call_id, "choices": [{"message": {"content": json.dumps(answer)}}]}

    class ScoredHost(host_type):
        """Use the official packet host with a fixture-only measurement reply."""
        def _serve(self, process):
            writer = process.stdin

            class ScoredWriter:
                def write(self, text):
                    frame = json.loads(text)
                    if frame.get("type") == "candidate_response":
                        frame["summary"] = {"metrics": {"macro_f1": 0.7256}}
                        text = json.dumps(frame) + "\n"
                    return writer.write(text)

                def __getattr__(self, name):
                    return getattr(writer, name)

            process.stdin = ScoredWriter()
            try:
                super()._serve(process)
            finally:
                process.stdin = writer

    host = ScoredHost(start, model, history=[{"id": "fixture-history"}])
    with _process("train", baselines, work, root, env, image, (training, validation)) as proc:
        thread = host.serve(proc)
        try:
            assert proc.wait(timeout=100) == 0, proc.stderr.read()
            diagnostics = proc.stderr.read()
            thread.join(timeout=5)
            assert not thread.is_alive()
            assert not host.failure, host.failure
            assert host.record["history_ids"] == ["fixture-history"]
            assert host.record["model_call_ids"] == replies
            assert len(replies) == (2 if task == "A" else 1)
            assert host.record["selected_artifact_id"] == ("model-test-1" if task == "A" else "fixture-parent")
            if not image:
                assert ("SMOKE_TRAIN_STATUS=completed" in diagnostics) == (task == "A"), diagnostics
            return host.record["reason"]
        finally:
            if proc.poll() is None:
                proc.kill()
                thread.join(timeout=5)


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
            _prediction(baselines, work, root, env, task, expected, example, args.docker_image)
            result = _round(Host, baselines, work, root, env, task, expected, training, validation, args.docker_image)
            print(f"{task}: two prediction results delivered before EOF, round acknowledged, {result}")


if __name__ == "__main__":
    main()
