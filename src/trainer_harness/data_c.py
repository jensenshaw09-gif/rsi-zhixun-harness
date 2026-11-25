"""Audit the unmodified original CPU C guide with only Python's standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

ARCHIVE_SHA256 = "6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f"
EXPECTED = {"train": 113089, "validation": 23049}
FEATURE_PATHS = [json.dumps([["key", key], ["index", i]], separators=(",", ":"))
                 for key, count in (("sensors", 21), ("settings", 3)) for i in range(count)]


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key: " + key)
        obj[key] = value
    return obj


def strict_json(raw):
    def reject(value):
        raise ValueError("nonfinite JSON number: " + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def flatten(inputs):
    """Validate the complete C input shape and return baseline-order paths."""
    if not isinstance(inputs, dict) or set(inputs) != {"sensors", "settings"}:
        raise ValueError("predictor inputs schema or target leakage")
    for key, count in (("sensors", 21), ("settings", 3)):
        values = inputs[key]
        if not isinstance(values, list) or len(values) != count or not all(number(v) for v in values):
            raise ValueError(f"{key} must contain exactly {count} finite numeric scalars")
    return FEATURE_PATHS.copy()


def predictor_request(row):
    flatten(row["inputs"])
    return {"task": "regression", "inputs": row["inputs"]}


def entity_key(meta):
    subset, unit = meta.get("source_subset"), meta.get("unit")
    if subset not in {"FD001", "FD002", "FD003", "FD004"} or type(unit) is not int or unit < 1:
        raise ValueError("invalid composite C entity")
    return (subset, unit)


def parse_row(row):
    if not isinstance(row, dict) or set(row) != {"id", "inputs", "answer", "meta"}:
        raise ValueError("invalid row schema")
    predictor_request(row)
    answer, meta = row["answer"], row["meta"]
    if not number(answer) or answer < 0 or int(answer) != answer:
        raise ValueError("invalid C target")
    if not isinstance(meta, dict) or set(meta) != {"source_subset", "source_split", "unit", "cycle", "window_size"}:
        raise ValueError("invalid metadata schema")
    entity = entity_key(meta)
    cycle = meta["cycle"]
    if type(cycle) is not int or cycle < 1 or type(meta["window_size"]) is not int or meta["window_size"] != 1 or meta["source_split"] != "train":
        raise ValueError("invalid lifecycle metadata")
    expected_id = f"{entity[0].lower()}_train_u{entity[1]:04d}_c{cycle:05d}"
    if row["id"] != expected_id:
        raise ValueError("sample ID does not match metadata")
    return entity, cycle, int(answer)


def parse_split(path):
    ids, entities = set(), {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                if not line.strip():
                    raise ValueError("blank JSONL record")
                row = strict_json(line)
                entity, cycle, answer = parse_row(row)
                if row["id"] in ids:
                    raise ValueError("duplicate sample ID")
                ids.add(row["id"])
                records = entities.setdefault(entity, {})
                if cycle in records:
                    raise ValueError("duplicate entity cycle")
                records[cycle] = answer
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not ids:
        raise ValueError("empty dataset")
    for entity, records in entities.items():
        last = max(records)
        if len(records) != last or min(records) != 1 or any(target != last - cycle for cycle, target in records.items()):
            raise ValueError(f"incomplete lifecycle or incorrect target: {entity}")
    return ids, entities


def validate_splits(splits):
    train_ids, train_entities = splits["train"]
    val_ids, val_entities = splits["validation"]
    if train_ids & val_ids:
        raise ValueError("sample overlap")
    if train_entities.keys() & val_entities.keys():
        raise ValueError("entity overlap")


def snapshot(root, archive):
    archive_hash = file_hash(archive)
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("archive SHA256 differs from pinned original")
    extracted = {}
    with zipfile.ZipFile(archive) as z:
        names = [info.filename for info in z.infolist() if not info.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive member")
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if set(names) != actual:
            raise ValueError("archive and extracted file lists differ")
        for name in names:
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name or (root / p).is_symlink():
                raise ValueError("unsafe archive member")
            member_hash = hashlib.sha256(z.read(name)).hexdigest()
            tree_hash = file_hash(root / p)
            if member_hash != tree_hash:
                raise ValueError("archive/extracted mismatch: " + name)
            extracted[name] = tree_hash
    return {"archive_sha256": archive_hash, "members_sha256": dict(sorted(extracted.items()))}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_profile(profile, config):
    if profile not in {"B", "C"} or config.get("profile") != profile or config.get("task") != "regression":
        raise ValueError("wrong profile or task")
    if profile == "B" and (config.get("classes") or config.get("hidden") != 24 or config.get("target_unit") != "minutes"):
        raise ValueError("wrong B RUL regression configuration")


def audit(root, archive, output):
    root, archive, output = root.resolve(), archive.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("output must be outside original package")
    before = snapshot(root, archive)
    info = strict_json((root / "baseline-info.json").read_text(encoding="utf-8"))
    training = strict_json((root / "training.json").read_text(encoding="utf-8"))
    config = strict_json((root / "baselines/configs/C.json").read_text(encoding="utf-8"))
    validate_profile("C", config)
    if info["id"] != "cpu-c-guide-20261110-v1" or info["task"] != "regression" or training["task"] != "regression" or training["parameter_count"] != 833:
        raise ValueError("wrong profile or task")
    if info["checkpoint_sha256"] != "sha256:" + before["members_sha256"]["checkpoint.npz"]:
        raise ValueError("checkpoint hash mismatch")
    for split in EXPECTED:
        if training[split + "_sha256"] != "sha256:" + before["members_sha256"]["public/" + split + ".jsonl"]:
            raise ValueError("data hash mismatch")
    for name, value in training["source_sha256"].items():
        if value != "sha256:" + before["members_sha256"]["baselines/" + name]:
            raise ValueError("source hash mismatch: " + name)
    splits = {s: parse_split(root / "public" / (s + ".jsonl")) for s in EXPECTED}
    validate_splits(splits)
    for s, count in EXPECTED.items():
        if len(splits[s][0]) != count or training[s + "_rows"] != count:
            raise ValueError("unexpected row count: " + s)
    after = snapshot(root, archive)
    if before != after:
        raise ValueError("original source changed during audit")
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "sources.json", {"archive": str(archive), "package_root": str(root), "before": before, "after": after, "upstream_source_package_sha256": info["source_package_sha256"], "identity_note": "upstream source package and current guide archive are distinct artifacts"})
    dump(output / "schema.json", {"profile": "C", "model_task": "regression", "target_unit": "cycles", "input_features": 24, "feature_paths": FEATURE_PATHS, "feature_order_basis": "baselines/data.py flatten: sorted dictionary keys, list index order", "predictor_request_keys": ["task", "inputs"], "predictor_request_task": "regression", "entity_key": ["meta.source_subset", "meta.unit"], "target": "complete training sequence max(cycle) - cycle", "obsolete_B_config": "baselines/configs/B.json is classification; do not use for task B; use dedicated B RUL package (34 inputs, minutes, 865 parameters)"})
    with (output / "registry.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for split in EXPECTED:
            for (subset, unit), records in sorted(splits[split][1].items()):
                row = {"dataset_id": "C/public/" + split, "sha256": before["members_sha256"]["public/" + split + ".jsonl"], "source": str(root / "public" / (split + ".jsonl")), "entity_id": {"source_subset": subset, "unit": unit}, "event_time": {"unit": "cycle", "first": min(records), "last": max(records)}, "released_at": "unknown", "label_released_at": "unknown", "role": "initial_train" if split == "train" else "development_selection", "seen_by_initial_checkpoint": True if split == "train" else "unknown", "observed_by_planner": "unknown", "allowed_train": split == "train", "allowed_select": split == "validation", "allowed_final_eval": False, "rows": len(records)}
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    stats = {s: {"rows": len(ids), "entities": len(entities), "subset_entities": {subset: sum(1 for key in entities if key[0] == subset) for subset in ("FD001", "FD002", "FD003", "FD004")}} for s, (ids, entities) in splits.items()}
    dump(output / "audit.json", {"splits": stats, "sample_overlap": 0, "composite_entity_overlap": 0, "lifecycle": "all cycles contiguous from 1; target=max(cycle)-cycle; final target=0", "feature_only": True, "source_unchanged": before == after, "engineering_replay": "E: known-data engineering replay", "unseen_V": "not established"})
    (output / "README.md").write_text("# C data audit\n\nRun python src/trainer_harness/data_c.py audit with --package-root, --archive, and --output-dir. The tool pins the original archive, compares every extracted member and repeats the hashes after reading all rows. sources.json distinguishes the upstream package identity from the current guide zip. Predictor requests contain only task=regression and inputs; C identifies the profile, not the model task.\n\nThe records cover complete NASA training lifecycles with composite subset/unit identity. Cycle is an ordinal, not a release timestamp. Training was seen by the initial checkpoint; validation visibility and release times remain unknown. Validation supports development selection only. E denotes known-data engineering replay; unseen V generalization is not established. The embedded B classification configuration is obsolete for task B; use the separate B RUL regression package (34 inputs, minutes, 865 parameters). No claim about genuine B failure time follows from observed snapshots.\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("audit")
    for option in ("package-root", "archive", "output-dir"):
        cmd.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    audit(args.package_root, args.archive, args.output_dir)


if __name__ == "__main__":
    main()
