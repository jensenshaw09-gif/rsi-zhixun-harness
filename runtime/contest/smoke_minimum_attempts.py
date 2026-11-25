"""Replay measured experiments and narrow-window protection using only local Docker."""

import argparse
import base64
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

import smoke_test as smoke


STATE_FILE = "contest-iterations.json"
GIB = 1024**3
VOLUMES = {"/workspace": 4 * GIB, "/tmp": GIB, "/output": GIB}
MIN_PUBLIC_ROWS_FOR_ADOPTION = 64
MINIMUM_ATTEMPTS = 3
CANDIDATE_FILES = {"checkpoint.npz", "training.json", "history.jsonl"}


def digest(data):
    return "sha256:" + sha256(data).hexdigest()


def file_digest(path):
    from hashlib import file_digest as hash_file

    with path.open("rb") as stream:
        return "sha256:" + hash_file(stream, "sha256").hexdigest()


def docker_args():
    args = ["docker", "run", "--rm", "-i", "--pull", "never", "--platform", "linux/amd64", "--network", "none",
            "--read-only", "--cpus", "2", "--memory", "4g", "--memory-swap", "4g"]
    for path, quota in VOLUMES.items():
        args.extend(["--tmpfs", f"{path}:rw,nosuid,nodev,size={quota},mode=1777"])
    return args


def docker_process(command, baselines, work, parent, env, image, projections=(), state=None):
    args = docker_args()
    if command == "train":
        args.extend(["--mount", f"type=bind,source={parent},target=/previous,readonly"])
        for source, name in zip(projections, ("train", "validation"), strict=True):
            args.extend(["--mount", f"type=bind,source={source},target=/data/{name}.jsonl,readonly"])
        if state is not None:
            args.extend(["--mount", f"type=bind,source={state},target=/state,readonly"])
    if command == "predict":
        args.extend(["--mount", f"type=bind,source={parent},target=/model,readonly",
                     "-e", f"CONTEST_PREDICTION_CONTEXT={env['CONTEST_PREDICTION_CONTEXT']}",
                     "-e", "CONTEST_ARTIFACT_PATH=/model/checkpoint.npz"])
    args.extend([image, "python3", "/app/harness.py", command])
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", env=env)


def runtime_probe(image, image_tar):
    with tarfile.open(image_tar) as archive:
        saved, = json.load(archive.extractfile("manifest.json"))
        descriptor, = json.load(archive.extractfile("index.json"))["manifests"]
        config_sha = digest(archive.extractfile(saved["Config"]).read())
    info, = json.loads(subprocess.check_output(["docker", "image", "inspect", image], encoding="utf-8", timeout=30))
    assert image in saved["RepoTags"] and info["Descriptor"]["digest"] == descriptor["digest"]
    assert info["Descriptor"]["annotations"]["config.digest"] == config_sha
    assert (info["Os"], info["Architecture"]) == ("linux", "amd64")
    script = r'''
import json, os, platform
from pathlib import Path

def read_limit(name):
    return Path('/sys/fs/cgroup', name).read_text().strip()

root_mode = next(line.split()[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines()
                 if line.split()[4] == '/')
sizes = {}
for path in ('/workspace', '/tmp', '/output'):
    stat = os.statvfs(path)
    sizes[path] = stat.f_frsize * stat.f_blocks
print(json.dumps(dict(machine=platform.machine(), cpu=read_limit('cpu.max'), memory=read_limit('memory.max'),
                      swap=read_limit('memory.swap.max'), root_readonly='ro' in root_mode,
                      interfaces=os.listdir('/sys/class/net'), volumes=sizes)))
'''
    actual = json.loads(subprocess.check_output([*docker_args(), image, "python3", "-c", script],
                                                encoding="utf-8", timeout=30))
    quota, period = map(int, actual["cpu"].split())
    assert actual["machine"] == "x86_64" and quota == 2 * period and int(actual["memory"]) == 4 * GIB
    assert actual["swap"] == "0" and actual["root_readonly"] and actual["interfaces"] == ["lo"]
    assert actual["volumes"] == VOLUMES
    return {"image": image, "image_manifest_sha256": descriptor["digest"], "image_config_sha256": config_sha,
            "image_tar_sha256": file_digest(image_tar), "runtime": actual}


def check_candidate(files, checkpoint, task, action):
    import numpy as np

    assert set(files) == CANDIDATE_FILES
    report = json.loads(files["training.json"])
    assert report["profile"] == task and report["batch_size"] == action["batch_size"]
    assert report["checkpoint_sha256"] == digest(files["checkpoint.npz"])
    assert report["parent_checkpoint_sha256"] == file_digest(checkpoint)
    epoch_delta = action["extra_epochs"]
    step_delta = epoch_delta * math.ceil(report["train_rows"] / action["batch_size"])
    assert report["final_epochs"] == report["initial_epochs"] + epoch_delta
    assert report["final_steps"] == report["initial_steps"] + step_delta
    assert report["learning_rate"] == (0.002 if task == "C" else 0.003) * action["learning_rate_multiplier"]
    assert len(files["history.jsonl"].splitlines()) == epoch_delta
    with np.load(checkpoint, allow_pickle=False) as before, np.load(io.BytesIO(files["checkpoint.npz"]), allow_pickle=False) as after:
        original = json.loads(str(before["metadata"]))
        updated = json.loads(str(after["metadata"]))
        assert updated["steps"] == original["steps"] + step_delta == report["final_steps"]
        assert updated["epochs"] == original["epochs"] + epoch_delta == report["final_epochs"]
        assert updated["batch_size"] == action["batch_size"]
        assert updated.get("target_unit") == original.get("target_unit")
        assert all(np.array_equal(before[name], after[name]) for name in ("mean", "scale"))
        for moment in ("adam_first_", "adam_second_"):
            keys = [name for name in before.files if name.startswith(moment)]
            assert len(keys) == 4 and any(not np.array_equal(before[name], after[name]) for name in keys)
    return report


def check_public_row_gate(task, iteration, experiment, adopted):
    assert iteration["gate_mode"] == "public_rows", iteration
    rows = iteration["validation_rows"]
    assert iteration["validation_entity_count"] == 0
    assert iteration["validation_missing_entity_rows"] == rows
    panels = experiment["paired_panels"]
    counts = [(rows + 1) // 2, rows // 2]
    assert set(panels) == {"parent", "candidate"} and min(counts) >= 15
    assert all([panel["rows"] for panel in scope] == counts for scope in panels.values())
    if rows < MIN_PUBLIC_ROWS_FOR_ADOPTION:
        assert not adopted and iteration["gate_reason"] == "insufficient_public_rows", iteration
    if adopted:
        parent, candidate = experiment["parent_metrics"], experiment["candidate_metrics"]
        assert min(counts) >= 32
        assert iteration["gate_reason"] == "adopt"
        assert candidate["rmse"] <= parent["rmse"] * 0.995
        assert experiment["host_primary_metric"] <= parent["rmse"] * 0.995
        pairs = [(left["metrics"], right["metrics"]) for left, right in zip(panels["parent"], panels["candidate"], strict=True)]
        assert all(after["rmse"] <= before["rmse"] for before, after in pairs)
        field = "mae" if task == "B" else "positive_error_p95"
        for before, after in [(parent, candidate), *pairs]:
            limit = max(before[field], 1e-12) * 0.01 if task == "B" else max(1, before[field] * 0.01)
            assert after[field] - before[field] <= limit


class WireReceipts:
    """Capture exact candidate and state bytes from SDK chunk packets."""

    def __init__(self, state_sha, candidate_id):
        self.parent_state_sha = state_sha
        self.candidate_id = candidate_id
        self.pending = None
        self.uploads = {}
        self.finished = set()
        self.candidate = None
        self.saved_state = None

    def receive(self, frame):
        kind = frame["type"]
        if kind == "upload_begin_request":
            assert self.pending is None
            manifest = {item["path"]: item for item in frame["files"]}
            expected = {STATE_FILE} if frame["kind"] == "state" else CANDIDATE_FILES
            assert set(manifest) == expected
            self.pending = (frame["kind"], manifest, {path: bytearray() for path in manifest})
        elif kind == "upload_chunk_request":
            assert frame["upload_id"] not in self.finished
            _, _, files = self.uploads[frame["upload_id"]]
            data = files[frame["path"]]
            assert len(data) == frame["offset"]
            data.extend(base64.b64decode(frame["data_base64"], validate=True))
        elif kind == "upload_finish_request":
            assert frame["upload_id"] not in self.finished
            self.finished.add(frame["upload_id"])
        elif kind == "candidate_request":
            assert self.candidate is None
            self.candidate = (frame, self.finished_upload(frame["upload_id"], "candidate"))
        elif kind == "state_request":
            assert self.saved_state is None and frame["parent_state_sha256"] == self.parent_state_sha
            files = self.finished_upload(frame["upload_id"], "state")
            self.saved_state = (files[STATE_FILE], digest(files[STATE_FILE]))

    def send(self, frame):
        kind = frame["type"]
        if kind == "upload_begin_response":
            assert self.pending is not None and frame["upload_id"] not in self.uploads
            self.uploads[frame["upload_id"]] = self.pending
            self.pending = None
        elif kind == "candidate_response":
            _, files = self.candidate
            report = json.loads(files["training.json"])
            frame["artifact_id"] = self.candidate_id
            frame["summary"] = {"metrics": report["validation_after"]}
        elif kind == "state_response":
            frame["state_sha256"] = self.saved_state[1]
        return frame

    def finished_upload(self, upload_id, expected_kind):
        assert upload_id in self.finished
        kind, manifest, buffers = self.uploads[upload_id]
        assert kind == expected_kind
        files = {path: bytes(content) for path, content in buffers.items()}
        for path, content in files.items():
            assert len(content) == manifest[path]["size_bytes"] and digest(content) == manifest[path]["sha256"]
        return files


def round_replay(host_type, work, env, image, task, index, projection, parent_id, parent, previous, history, state):
    checkpoint = parent / "checkpoint.npz"
    previous_state_digest = state[1] if state else ""
    expected_previous = previous[-1] if previous else None
    target = MINIMUM_ATTEMPTS
    task_kind = "classification" if task == "A" else "regression"
    metric = "macro_f1" if task == "A" else "rmse"
    controlled_keep = task == "B" and index == 2
    gated_attempt = len(previous) < target and not controlled_keep
    with projection[1].open("rb") as source:
        validation_rows = sum(bool(line.strip()) for line in source)
    coverage = task == "A" or validation_rows >= MIN_PUBLIC_ROWS_FOR_ADOPTION
    artifact = {"checkpoint_paths": [checkpoint.name], "code_paths": [],
                "predict_argv": ["python3", "/app/harness.py", "predict"]}
    start = {"type": "start", "protocol": "contest.harness.workspace.v2", "run_id": f"v6-local-{task}",
             "prompt": "offline v6 host prompt", "prompt_version": "industrial-workspace-flexible-v3",
             "dataset_key": task, "round_index": index, "max_output_tokens": 256,
             "model_name": "offline-fixture", "wall_seconds": 90, "artifacts": [],
             "parent_checkpoint_sha256": file_digest(checkpoint),
             "parent_artifact": {"artifact_id": parent_id, "artifact": artifact,
                                 "files": [{"path": checkpoint.name, "sha256": file_digest(checkpoint),
                                            "size_bytes": checkpoint.stat().st_size}]},
             "resource_limits": {"artifact_upload_protocol": "chunked-v1"},
             "task_contract": {"task": task_kind, "metric": metric,
                               "metric_direction": "higher" if task == "A" else "lower",
                               "public_projection": {"train_path": "/data/train.jsonl",
                                                     "validation_path": "/data/validation.jsonl"}}}
    if state:
        start.update(state_path="/state", state_sha256=previous_state_digest)
    wire = WireReceipts(previous_state_digest, f"fixture-{task}-candidate-{index}")
    replies = []
    action = None

    def model(messages, options):
        nonlocal action
        assert messages[0]["content"].count(start["prompt"]) == 1 and options["max_tokens"] == 256
        call_id = f"fixture-{task}-{index}-call-{len(replies) + 1}"
        if replies:
            assert gated_attempt and len(replies) == 1
            answer = {"selection": "candidate"}
        elif len(previous) < target:
            context = json.loads(messages[-1]["content"])
            planned = context["iteration_plan"]
            recipe_id = planned.get("preferred_recipe_id")
            if recipe_id is None:
                action = planned["preferred_action"]
                assert action not in planned["already_measured_on_this_parent_and_release"]
                assert context["previous_experiment"] == expected_previous
            else:
                action = planned["permitted_recipes"][recipe_id]
                assert planned["evidence_refs"] == (
                    ["current_release", expected_previous["candidate_id"]] if expected_previous else ["current_release"]
                )
                assert (context["previous_experiment"] or {}).get("candidate_id") == (
                    expected_previous["candidate_id"] if expected_previous else None
                )
            assert planned["number"] == len(previous) + 1 and planned["target"] == target and planned["required"]
            assert context["protection_coverage_available"] == coverage
            assert context["public_validation_rows"] == validation_rows
            if task in ("B", "C"):
                assert context["validation_entity_count"] is None
                assert context["protection_scope"] == "same public validation rows, paired odd/even panels, no entity inference"
            if recipe_id is not None:
                answer = {"recipe_id": "keep" if controlled_keep else recipe_id,
                          "evidence_refs": [] if controlled_keep else planned["evidence_refs"],
                          "hypothesis": "Compare the measured public validation result.",
                          "expected_evidence": "Use a paired public validation window."}
            elif controlled_keep:
                answer = {"kind": "keep", "stop_reason": "Control: keep once to prove no attempt is consumed."}
            else:
                evidence = "Compare current public validation metrics."
                if expected_previous:
                    evidence += f" Compare previous candidate {expected_previous['candidate_id']}."
                hypothesis = f"Recipe {len(previous) + 1}: test whether this continuation improves {metric}."
                answer = dict(action, kind="train", hypothesis=hypothesis,
                              expected_evidence=evidence)
        elif coverage:
            answer = {"kind": "keep", "stop_reason": "No additional proposal in this fixture."}
        else:
            # The completed minimum must not trigger more attempts on a below-floor window.
            answer = {"kind": "train", "extra_epochs": 1, "learning_rate_multiplier": 1,
                      "batch_size": 128, "hypothesis": "Control request on a narrow public window.",
                      "expected_evidence": "The serving policy should preserve the parent."}
        replies.append(call_id)
        return {"request_id": call_id, "choices": [{"message": {"content": json.dumps(answer)}}]}

    class ScoredHost(host_type):
        def _serve(self, process):
            reader, writer = process.stdout, process.stdin

            class Reader:
                def readline(self):
                    line = reader.readline()
                    if line:
                        wire.receive(json.loads(line))
                    return line

            class Writer:
                def write(self, line):
                    payload = wire.send(json.loads(line))
                    return writer.write(json.dumps(payload, ensure_ascii=False) + "\n")

                def __getattr__(self, name):
                    return getattr(writer, name)

            process.stdout, process.stdin = Reader(), Writer()
            try:
                super()._serve(process)
            finally:
                process.stdout, process.stdin = reader, writer

    host = ScoredHost(start, model, history=history)
    with docker_process("train", None, work, parent, env, image, projection, state[0] if state else None) as process:
        thread = host.serve(process)
        try:
            exit_code = process.wait(timeout=100)
            diagnostics = process.stderr.read()
            thread.join(timeout=5)
            assert exit_code == 0 and not host.failure and not thread.is_alive(), (host.failure, diagnostics)
        finally:
            if process.poll() is None:
                process.kill()
            thread.join(timeout=5)

    record = host.record
    assert wire.pending is None and set(wire.uploads) == wire.finished
    assert record["history_ids"] == [item["id"] for item in history] and record["model_call_ids"] == replies
    assert 1 <= len(replies) <= (2 if gated_attempt else 1)
    iteration = record["configuration"].get("iteration")
    assert iteration["completed_attempts"] == len(previous) + int(gated_attempt)
    assert iteration["target_attempts"] == target
    next_state, measured_candidate = state, None
    if gated_attempt:
        assert wire.candidate is not None and wire.saved_state is not None and len(wire.uploads) == 2
        assert iteration["status"] == "measured"
        request, files = wire.candidate
        assert request["artifact"] == artifact and request["parent_artifact_id"] == parent_id
        assert request["parent_checkpoint_sha256"] == start["parent_checkpoint_sha256"]
        report = check_candidate(files, checkpoint, task, action)
        experiment = iteration["candidate"]
        assert experiment["candidate_id"] == wire.candidate_id and experiment["round"] == index
        assert experiment["action"] == action and experiment["selected_artifact_id"] == record["selected_artifact_id"]
        assert experiment["parent_sha256"].removeprefix("sha256:") == start["parent_checkpoint_sha256"].removeprefix("sha256:")
        assert experiment["candidate_sha256"].removeprefix("sha256:") == report["checkpoint_sha256"].removeprefix("sha256:")
        assert expected_previous is None or expected_previous["candidate_id"] in experiment["expected_evidence"]
        for field in ("train_sha256", "validation_sha256"):
            assert experiment[field].removeprefix("sha256:") == report[field].removeprefix("sha256:")
        assert (experiment["parent_steps"], experiment["candidate_steps"]) == (report["initial_steps"], report["final_steps"])
        assert experiment["host_primary_metric"] == report["validation_after"][metric]
        assert all(math.isfinite(experiment[field][metric]) for field in ("parent_metrics", "candidate_metrics"))
        if task in ("B", "C"):
            check_public_row_gate(task, iteration, experiment, record["selected_artifact_id"] == wire.candidate_id)
        if index == 1 and task != "A":
            assert record["selected_artifact_id"] == wire.candidate_id and len(replies) == 2, record["reason"]
        previous = [*previous, experiment]
        measured_candidate = work / wire.candidate_id
        measured_candidate.mkdir()
        (measured_candidate / checkpoint.name).write_bytes(files[checkpoint.name])
    else:
        assert wire.candidate is None
        assert iteration["status"] == ("model_kept" if coverage or controlled_keep else "quota_met")
        assert controlled_keep or len(previous) == target
        assert record["selected_artifact_id"] == parent_id
    if wire.saved_state:
        data, state_digest = wire.saved_state
        loaded = json.loads(data)
        assert loaded == {"schema": 1, "dataset_key": task, "run_id": start["run_id"], "experiments": previous}
        state_dir = work / f"state-{task}-{index}"
        state_dir.mkdir()
        (state_dir / STATE_FILE).write_bytes(data)
        next_state = (state_dir, state_digest)
    assert next_state is not None
    assert record["selected_artifact_id"] in (parent_id, wire.candidate_id)
    if record["selected_artifact_id"] == wire.candidate_id:
        assert measured_candidate is not None
        parent = measured_candidate
    return record, parent, next_state, previous, measured_candidate


def project(public, work, task, cap):
    paths, first, rows_data = [], None, {}
    for name in ("train", "validation"):
        source = public / "public" / f"{name}.jsonl"
        path = work / f"{task}-{name}-{'full' if cap is None else cap}.jsonl"
        first = smoke._rows(source, path, task, cap)
        with path.open(encoding="utf-8") as handle:
            count = sum(set(json.loads(line)) == {"id", "inputs", "answer"} for line in handle)
        with source.open(encoding="utf-8") as original:
            assert count == (sum(1 for _ in original) if cap is None else cap)
        paths.append(path)
        rows_data[name] = {"rows": count, "source_sha256": file_digest(source), "projection_sha256": file_digest(path)}
    return paths, first, rows_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-archive", type=Path, required=True)
    parser.add_argument("--public-fixtures", type=Path, required=True)
    parser.add_argument("--image-tar", type=Path, required=True)
    parser.add_argument("--docker-image", default="zhixun-harness:1.0.4-h0-v9-test")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    assert file_digest(args.sdk_archive) == "sha256:" + smoke.SDK_HASH
    receipt = runtime_probe(args.docker_image, args.image_tar)
    receipt.update(scope="local Docker and simulated SDK host only; no network or official trial", tasks={})
    print("Verified image digest and offline 2 CPU / 4 GiB sandbox", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    smoke._process = docker_process
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="v6-minimum-attempts-", dir=args.work_dir) as temp:
        work = Path(temp).resolve()
        with tarfile.open(args.sdk_archive) as archive:
            archive.extractall(work, filter="data")
        sys.path.insert(0, str(work / "contest-harness-sdk-1.0.4"))
        from tests.support import Host

        for task in "ABC":
            public = (args.public_fixtures / smoke.PACKS[task]).resolve()
            first_projection, sample, first_rows = project(public, work, task, None)
            later_projection, _, later_rows = project(public, work, task, 32) if task != "A" else (first_projection, sample, first_rows)
            parent_id, parent = f"fixture-{task}-baseline", public
            initial_hash = file_digest(parent / "checkpoint.npz")
            state, previous, history, state_digests = None, [], [], []
            for index in range(1, 11):
                if index == 2 and task != "A":
                    assert parent_id == history[0]["selected_artifact_id"] == previous[0]["candidate_id"]
                    assert file_digest(parent / "checkpoint.npz").removeprefix("sha256:") == previous[0]["candidate_sha256"].removeprefix("sha256:")
                projection = first_projection if index == 1 else later_projection
                record, parent, state, previous, measured = round_replay(
                    Host, work, env, args.docker_image, task, index, projection, parent_id, parent,
                    previous, history, state)
                history.append(dict(record, id=f"fixture-{task}-history-{index}"))
                state_digests.append(state[1])
                parent_id = record["selected_artifact_id"]
                if measured is not None:
                    kind = "classification" if task == "A" else "regression"
                    smoke._prediction(None, work, measured, env, task, kind, sample, args.docker_image, measured.name)
                iteration = record["configuration"].get("iteration")
                status = iteration["status"] if iteration is not None else "regular_keep"
                print(f"{task} round {index}: {status}; completed={len(previous)}; selected={parent_id}", flush=True)
            assert len(previous) == 3 and len(history) == 10
            assert len({item["candidate_id"] for item in previous}) == 3
            assert file_digest(public / "checkpoint.npz") == initial_hash
            if task in ("B", "C"):
                assert file_digest(parent / "checkpoint.npz") != initial_hash
                assert all(record["selected_artifact_id"] == previous[0]["candidate_id"] for record in history)
                assert file_digest(parent / "checkpoint.npz").removeprefix("sha256:") == previous[0]["candidate_sha256"].removeprefix("sha256:")
            kind = "classification" if task == "A" else "regression"
            smoke._prediction(None, work, parent, env, task, kind, sample, args.docker_image, parent_id)
            receipt["tasks"][task] = {"first_rows": first_rows, "later_rows": later_rows, "experiments": previous,
                                      "rounds_acknowledged": len(history), "state_digests": state_digests,
                                      "selected_artifact_id": parent_id, "selected_sha256": file_digest(parent / "checkpoint.npz"),
                                      "raw_round_records": history}
    receipt["elapsed_seconds"] = round(time.monotonic() - start, 2)
    args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"30 rounds / nine measured experiments verified: {args.receipt}", flush=True)


if __name__ == "__main__":
    main()
