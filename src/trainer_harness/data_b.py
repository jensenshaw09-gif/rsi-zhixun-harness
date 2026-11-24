"""Read-only standard-library audit of original B RUL development package."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import zipfile

ARCHIVE_SHA256 = "68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68"
FEATURES = sorted(("rms", "peak", "peak_to_peak", "mean_abs", "kurtosis", "skewness",
                   "crest_factor", "shape_factor", "impulse_factor", "margin_factor",
                   "spectral_centroid", "spectral_rms", "spectral_kurtosis", "dominant_freq",
                   "band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k"))
PATHS = [json.dumps([["key", "features"], ["key", c], ["key", f]], ensure_ascii=False,
                    separators=(",", ":")) for c in ("horizontal", "vertical") for f in FEATURES]
FORBIDDEN = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots",
             "snapshot", "bearing", "answer", "target", "label", "id", "unit", "cycle"}


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def pairs_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def strict_json(raw):
    def reject(value):
        raise ValueError("nonfinite JSON number: " + value)
    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            reject(value)
        return parsed
    return json.loads(raw, object_pairs_hook=pairs_unique, parse_constant=reject,
                      parse_float=finite_float)


def flatten(inputs):
    # Check containers as well as leaves: empty extra branches have no paths.
    if not isinstance(inputs, dict) or set(inputs) != {"features"}:
        raise ValueError("B input schema differs from original")
    features = inputs["features"]
    if not isinstance(features, dict) or set(features) != {"horizontal", "vertical"}:
        raise ValueError("B feature channels differ from original")
    for channel in ("horizontal", "vertical"):
        if not isinstance(features[channel], dict) or set(features[channel]) != set(FEATURES):
            raise ValueError("B channel schema differs from original")
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN:
                    raise ValueError("target or identity leakage in input: " + key)
                visit(value[key], path + [["key", key]], depth + 1)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, path + [["index", index]], depth + 1)
        elif type(value) in (int, float) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(value)
        else:
            raise ValueError("inputs must contain finite numeric features only")
    visit(inputs, [], 0)
    if paths != PATHS:
        raise ValueError("B input schema differs from original 34 feature paths")
    return paths, values


def validate_config(config, info, training):
    for item in (config, info, training):
        if item.get("task") != "regression" or item.get("target_unit") != "minutes":
            raise ValueError("B requires dedicated regression in minutes")
    if config.get("profile") != "B" or config.get("classes") != [] or config.get("hidden") != 24:
        raise ValueError("wrong B profile")
    if info.get("dataset_key") != "B" or training.get("profile") != "B":
        raise ValueError("wrong dataset profile")
    if info.get("parameter_count") != 865 or training.get("parameter_count") != 865 or training.get("input_features") != 34:
        raise ValueError("unexpected model dimensions")


def parse_dataset(raw):
    seen = set()
    groups = collections.defaultdict(dict)
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"line {number}: empty line")
        row = strict_json(line)
        if not isinstance(row, dict) or set(row) != {"id", "inputs", "answer", "meta"}:
            raise ValueError(f"line {number}: invalid row schema")
        identity, meta, answer = row["id"], row["meta"], row["answer"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: duplicate or invalid id")
        seen.add(identity)
        flatten(row["inputs"])
        if type(answer) not in (int, float) or not math.isfinite(answer) or answer < 0:
            raise ValueError(f"line {number}: invalid target")
        if not isinstance(meta, dict) or set(meta) != {"bearing", "snapshot", "source"}:
            raise ValueError(f"line {number}: invalid metadata")
        bearing, snapshot, source = meta["bearing"], meta["snapshot"], meta["source"]
        if not isinstance(bearing, str) or not re.fullmatch(r"Bearing[1-3]_[1-5]", bearing):
            raise ValueError(f"line {number}: invalid bearing")
        if type(snapshot) is not int or snapshot < 1 or identity != f"xjtu_{bearing}_s{snapshot:06d}":
            raise ValueError(f"line {number}: inconsistent id/snapshot")
        condition = {"1": "35Hz12kN", "2": "37.5Hz11kN", "3": "40Hz10kN"}[bearing[7]]
        expected_source = f"XJTU-SY_Bearing_Datasets/{condition}/{bearing}/{snapshot}.csv"
        if not isinstance(source, str) or source != expected_source:
            raise ValueError(f"line {number}: inconsistent source")
        if snapshot in groups[bearing]:
            raise ValueError(f"line {number}: duplicate bearing snapshot")
        groups[bearing][snapshot] = answer
    if not seen:
        raise ValueError("empty dataset")
    details = {}
    for bearing, snapshots in sorted(groups.items()):
        end = max(snapshots)
        if set(snapshots) != set(range(1, end + 1)):
            raise ValueError(f"{bearing}: lifecycle snapshots not contiguous from 1")
        if any(target != end - n for n, target in snapshots.items()):
            raise ValueError(f"{bearing}: target differs from last observed snapshot minus snapshot")
        details[bearing] = {"rows": len(snapshots), "first_snapshot": 1,
                            "last_observed_snapshot": end, "first_target_minutes": end - 1,
                            "last_target_minutes": snapshots[end]}
    return {"ids": seen, "entities": details, "rows": len(seen)}


def check_split(train, validation):
    ids = train["ids"] & validation["ids"]
    entities = set(train["entities"]) & set(validation["entities"])
    if ids or entities:
        raise ValueError(f"split overlap: samples={len(ids)}, bearings={sorted(entities)}")


def snapshot(root, archive):
    archive_bytes = archive.read_bytes()
    if digest(archive_bytes) != "sha256:" + ARCHIVE_SHA256:
        raise ValueError("archive hash differs from pinned original")
    files = {}
    with zipfile.ZipFile(archive) as z:
        names = [x.filename for x in z.infolist() if not x.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive member")
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or chr(92) in name:
                raise ValueError("unsafe archive member")
            path = root.joinpath(*pure.parts)
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or symlink extracted file: " + name)
            inside = z.read(name)
            extracted = path.read_bytes()
            if inside != extracted:
                raise ValueError("archive/extracted mismatch: " + name)
            files[name] = {"sha256": digest(inside), "size": len(inside)}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files):
        raise ValueError("extracted tree contains missing or extra files")
    return {"archive_sha256": digest(archive_bytes), "archive_size": len(archive_bytes), "members": files}


def verify_report_hashes(training, info, files):
    refs = {"public/train.jsonl": training["train_sha256"],
            "public/validation.jsonl": training["validation_sha256"],
            "baselines/configs/B.json": training["profile_sha256"],
            "checkpoint.npz": training["checkpoint_sha256"]}
    refs.update({"baselines/" + name: value for name, value in training["source_sha256"].items()})
    if info["checkpoint_sha256"] != refs["checkpoint.npz"]:
        raise ValueError("checkpoint report identities disagree")
    for name, expected in refs.items():
        if files[name]["sha256"] != expected:
            raise ValueError("report hash mismatch: " + name)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def audit(root, archive, output):
    before = snapshot(root, archive)
    read_json = lambda name: strict_json((root / name).read_text(encoding="utf-8"))
    config, info, training = (read_json(p) for p in ("baselines/configs/B.json", "baseline-info.json", "training.json"))
    validate_config(config, info, training)
    verify_report_hashes(training, info, before["members"])
    datasets = {split: parse_dataset((root / "public" / (split + ".jsonl")).read_bytes())
                for split in ("train", "validation")}
    check_split(datasets["train"], datasets["validation"])
    if [datasets[x]["rows"] for x in ("train", "validation")] != [7032, 1679]:
        raise ValueError("unexpected row counts")
    after = snapshot(root, archive)
    if before != after:
        raise ValueError("source changed during audit")
    output.mkdir(parents=True, exist_ok=True)
    sources = {"package_root": str(root), "archive": str(archive),
               "upstream_source_package_sha256": training.get("source_package_sha256", "unknown"),
               "upstream_identity_note": "Upstream package identity is distinct from this archive; absent if unknown.",
               "before": before, "after": after, "archive_members_match_extracted_bytewise": True}
    schema = {"profile": "B", "task": "regression", "target_unit": "minutes", "parameter_count": 865,
              "feature_count": len(PATHS), "feature_paths_in_original_data_py_order": [json.loads(p) for p in PATHS],
              "predictor_request_keys": ["task", "inputs"], "excluded_from_predictor": ["id", "answer", "meta"]}
    registry = []
    for split, ds in datasets.items():
        for entity, detail in ds["entities"].items():
            registry.append({"dataset_id": "B/public/" + split, "sha256": before["members"]["public/" + split + ".jsonl"]["sha256"],
                "source": "cpu-b-rul-20261110-v1/public/" + split + ".jsonl", "entity_id": entity,
                "event_time": "unknown", "released_at": "unknown", "label_released_at": "unknown",
                "role": "train" if split == "train" else "selection",
                "seen_by_initial_checkpoint": True if split == "train" else "unknown",
                "observed_by_planner": "unknown", "allowed_train": split == "train",
                "allowed_select": split == "validation", "allowed_final_eval": False,
                "rows": detail["rows"], "snapshot_range": [1, detail["last_observed_snapshot"]]})
    result = {"rows": {s: d["rows"] for s, d in datasets.items()},
              "entities": {s: d["entities"] for s, d in datasets.items()},
              "sample_overlap": 0, "bearing_overlap": 0, "target_formula": "last_observed_snapshot - current_snapshot (minutes)",
              "lifecycle": "observed public sequences are contiguous from 1 through last observed snapshot; target ends at zero",
              "failure_time": "last observed snapshot is not an independently established precise failure time",
              "class_counts": "not applicable to B regression", "predictor_input": "inputs only",
              "replay_E": "known-data engineering replay", "replay_V": "not established"}
    write_json(output / "sources.json", sources)
    write_json(output / "schema.json", schema)
    write_json(output / "audit.json", result)
    (output / "registry.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in registry), encoding="utf-8")
    (output / "README.md").write_text("# B public data audit\n\nRun python src/trainer_harness/data_b.py audit --package-root <original-directory> --archive <original-zip> --output-dir <output>. The report records all member hashes before and after, and verifies byte-for-byte extraction. The upstream package identity, if absent, is unknown and is not the current ZIP identity.\n\nB is a 34-feature, 865-parameter regression in minutes. Only inputs enters prediction; id, meta, and answer are excluded. Lifecycle endpoints are last observed snapshots, not measured exact failure times. Training data are checkpoint-seen; validation seen status is unknown. Release times are unknown. E is engineering replay on known public data; unseen-distribution V is not established. The old B classification configurations in A/C packages must never be used for B.\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--package-root", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.package_root, args.archive, args.output_dir)
    print(json.dumps({"rows": result["rows"], "sample_overlap": result["sample_overlap"], "bearing_overlap": result["bearing_overlap"]}))


if __name__ == "__main__":
    main()
