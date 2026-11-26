"""Internal identity-preserving adapter around the official baseline predictor.

The caller owns isolation, resource limits and atomic publication. Nonzero exit
means that any output from this process is diagnostic only.
"""
import argparse
import json
import math
import sys
from pathlib import Path

LABELS = frozenset(("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"))


def validate_payload(task_id, payload):
    if task_id not in ("A", "B", "C"):
        raise ValueError("invalid task ID")
    if not isinstance(payload, dict) or set(payload) != {"outputs"}:
        raise ValueError("invalid prediction payload")
    output = payload["outputs"]
    if task_id == "A":
        if not isinstance(output, list) or len(output) != 6:
            raise ValueError("classification requires six scores")
        labels, scores = [], []
        for item in output:
            if not isinstance(item, dict) or set(item) != {"label", "score"}:
                raise ValueError("invalid classification item")
            labels.append(item["label"])
            score = item["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid classification score")
            scores.append(score)
        if len(set(labels)) != 6 or set(labels) != LABELS or abs(sum(scores) - 1.0) > 1e-9:
            raise ValueError("classification labels or sum invalid")
    else:
        if not isinstance(output, dict) or set(output) != {"value"}:
            raise ValueError("invalid regression output")
        value = output["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid regression value")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", choices=("A", "B", "C"), required=True)
    parser.add_argument("--source-root", required=True, help="official task pack root")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.source_root).resolve()))
    from baselines.model import Model
    from baselines.predict import predict
    from baselines.data import json_value

    if args.task_id == "C":
        # prediction.run invokes this worker by file, so the package root may
        # be absent from sys.path in a standalone executor installation.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from trainer_harness.executor.c_residual import load_c_checkpoint

        model = load_c_checkpoint(args.checkpoint, Model)
    else:
        model = Model.load(args.checkpoint)
    expected_task = "classification" if args.task_id == "A" else "regression"
    if model.meta.get("profile") != args.task_id or model.meta.get("task") != expected_task:
        raise ValueError("checkpoint task/profile mismatch")
    if args.task_id == "A" and (len(model.meta["classes"]) != 6 or set(model.meta["classes"]) != LABELS):
        raise ValueError("checkpoint classes mismatch")
    seen = set()
    for sequence, line in enumerate(sys.stdin):
        if not line.strip():
            raise ValueError("blank request line")
        row = json_value(line)
        if not isinstance(row, dict) or set(row) != {"request_seq", "sample_id", "inputs"}:
            raise ValueError("invalid request envelope")
        sample_id = row["sample_id"]
        if type(row["request_seq"]) is not int or row["request_seq"] != sequence:
            raise ValueError("request sequence mismatch")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("duplicate or invalid sample ID")
        seen.add(sample_id)
        payload = predict(model, row["inputs"])
        validate_payload(args.task_id, payload)
        print(json.dumps({"request_seq": sequence, "sample_id": sample_id, "payload": payload},
                         ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
