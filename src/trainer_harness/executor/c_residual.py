"""Optional C continuation with an eight-unit, condition-normalized residual.

The fixed six-condition routing and shared residual follow the Mission2
research package. This executor uses the live parent and its existing optimizer
state. No research checkpoint or saved normalization statistics are bundled.
"""

import argparse
import json
import math
from pathlib import Path
import re
import time

import numpy as np


BASE_FORMAT = "contest.cpu-mlp.v1"
FORMAT = "contest.cpu-c-condition-residual.v1"
BASE_PARAMETERS = ("w1", "b1", "w2", "b2")
BRANCH_SHAPES = {"res_u": (21, 8), "res_c": (8,), "res_v": (8, 1), "res_b": (1,)}
BRANCH_SEED = 20261117
BASE_PARAMETER_COUNT = 833
PARAMETER_COUNT = BASE_PARAMETER_COUNT + sum(math.prod(shape) for shape in BRANCH_SHAPES.values())
FEATURE_PATHS = [
    json.dumps([["key", name], ["index", i]], separators=(",", ":"))
    for name, width in (("sensors", 21), ("settings", 3)) for i in range(width)
]
NORMALIZER_SHAPES = {
    "centers": (6, 3),
    "setting_scale": (3,),
    "sensor_mean": (6, 21),
    "sensor_scale": (6, 21),
}
RESIDUAL_METADATA = ("condition_normalizer", "branch_birth_step", "migration_parent_sha256",
                     "normalizer_train_sha256")


def _normalizer_matrices(normalizer):
    if not isinstance(normalizer, dict) or set(normalizer) != NORMALIZER_SHAPES.keys():
        raise ValueError("incomplete C condition statistics")
    matrices = {}
    for name, shape in NORMALIZER_SHAPES.items():
        matrix = np.asarray(normalizer[name])
        if (matrix.dtype.kind not in "fi" or matrix.shape != shape
                or not np.isfinite(matrix).all()
                or (name.endswith("scale") and (matrix <= 0).any())):
            raise ValueError("invalid C condition statistic: " + name)
        matrices[name] = matrix.astype(np.float64, copy=False)
    if len(np.unique(matrices["centers"], axis=0)) != 6:
        raise ValueError("C condition centers must be distinct")
    return matrices


def validate_residual_metadata(meta):
    birth = meta.get("branch_birth_step")
    steps = meta.get("steps")
    if (meta.get("format") != FORMAT or meta.get("profile") != "C"
            or meta.get("paths") != FEATURE_PATHS or type(birth) is not int
            or type(steps) is not int or not 0 <= birth <= steps):
        raise ValueError("invalid C residual structure or optimizer lineage")
    for key in ("migration_parent_sha256", "normalizer_train_sha256"):
        if not isinstance(meta.get(key), str) or re.fullmatch(r"[0-9a-f]{64}", meta[key]) is None:
            raise ValueError("invalid C residual lineage digest: " + key)
    return _normalizer_matrices(meta.get("condition_normalizer"))


def _features(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
        raise ValueError("C residual requires finite sensor and setting values")
    return x


def _route(settings, centers, scale):
    distance = np.sum(((settings[:, None, :] - centers[None, :, :]) / scale) ** 2, axis=2)
    return np.argmin(distance, axis=1)


def fit_normalizer(inputs):
    """Fit six condition centers and sensor statistics from training inputs only."""
    x = _features(inputs)
    settings = x[:, 21:]
    labels = np.round(settings[:, 0])
    levels = np.unique(labels)
    if len(levels) != 6:
        raise ValueError("released training inputs do not contain six C conditions")
    centers = np.stack([settings[labels == level].mean(axis=0) for level in levels])
    scale = settings.std(axis=0)
    scale[scale < 1e-12] = 1
    route = _route(settings, centers, scale)
    if np.any(np.bincount(route, minlength=6) == 0):
        raise ValueError("released training inputs have an empty C condition")
    sensor_mean = np.stack([x[route == index, :21].mean(axis=0) for index in range(6)])
    sensor_scale = np.stack([x[route == index, :21].std(axis=0) for index in range(6)])
    sensor_scale[sensor_scale < 1e-12] = 1
    return {
        "centers": centers.tolist(),
        "setting_scale": scale.tolist(),
        "sensor_mean": sensor_mean.tolist(),
        "sensor_scale": sensor_scale.tolist(),
    }


class ConditionResidual:
    def __init__(self, meta, params, first, second, mean, scale):
        self.meta = meta
        self.params = params
        self.first = first
        self.second = second
        self.mean = mean
        self.scale = scale
        self.normalizer = validate_residual_metadata(meta)

    @classmethod
    def migrate(cls, parent, normalizer, parent_sha256, train_sha256):
        if (parent.meta.get("format") != BASE_FORMAT or parent.meta.get("profile") != "C"
                or parent.meta.get("paths") != FEATURE_PATHS or set(parent.params) != set(BASE_PARAMETERS)):
            raise ValueError("C residual migration requires the original C MLP")
        rng = np.random.default_rng(BRANCH_SEED)
        branch = {key: np.zeros(shape) for key, shape in BRANCH_SHAPES.items()}
        branch["res_u"] = rng.normal(0, 1 / math.sqrt(21), BRANCH_SHAPES["res_u"])
        params = {key: value.copy() for key, value in parent.params.items()}
        params.update(branch)
        first = {key: value.copy() for key, value in parent.first.items()}
        second = {key: value.copy() for key, value in parent.second.items()}
        for key, value in branch.items():
            first[key] = np.zeros_like(value)
            second[key] = np.zeros_like(value)
        meta = dict(parent.meta, format=FORMAT, parameter_count=PARAMETER_COUNT,
                    branch_birth_step=parent.meta["steps"], condition_normalizer=normalizer,
                    migration_parent_sha256=parent_sha256, normalizer_train_sha256=train_sha256)
        return cls(meta, params, first, second, parent.mean.copy(), parent.scale.copy())

    @classmethod
    def load(cls, path):
        from .checkpoint import inspect

        identity = inspect(path, "C")
        if identity["metadata"]["format"] != FORMAT:
            raise ValueError("expected a C residual checkpoint")
        with np.load(path, allow_pickle=False) as arrays:
            parameters = (*BASE_PARAMETERS, *BRANCH_SHAPES)
            meta = json.loads(str(arrays["metadata"]))
            return cls(meta, {key: arrays[key].copy() for key in parameters},
                       {key: arrays["adam_first_" + key].copy() for key in parameters},
                       {key: arrays["adam_second_" + key].copy() for key in parameters},
                       arrays["mean"].copy(), arrays["scale"].copy())

    def validate(self):
        if not all(np.isfinite(value).all() for group in (self.params, self.first, self.second)
                   for value in group.values()):
            raise ValueError("nonfinite C residual parameters or Adam tensors")

    def normalized(self, inputs):
        x = _features(inputs)
        base = np.clip((x - self.mean) / self.scale, -10, 10)
        normal = self.normalizer
        route = _route(x[:, 21:], normal["centers"], normal["setting_scale"])
        sensors = np.clip((x[:, :21] - normal["sensor_mean"][route])
                          / normal["sensor_scale"][route], -10, 10)
        return base, sensors

    def _forward(self, base, sensors):
        p = self.params
        hidden = np.tanh(base @ p["w1"] + p["b1"])
        residual = np.tanh(sensors @ p["res_u"] + p["res_c"])
        logits = (hidden @ p["w2"] + p["b2"]) + (residual @ p["res_v"] + p["res_b"])
        return hidden, residual, logits[:, 0]

    def predict(self, inputs):
        _, _, output = self._forward(*self.normalized(inputs))
        return np.maximum(0, output * self.meta["target_scale"] + self.meta["target_mean"])

    def _loss_grad(self, base, sensors, target):
        hidden, residual, output = self._forward(base, sensors)
        error = output - target
        delta = (2 * error / len(base))[:, None]
        base_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
        branch_delta = (delta @ self.params["res_v"].T) * (1 - residual ** 2)
        return float(np.sum(error ** 2)), {
            "w1": base.T @ base_delta, "b1": base_delta.sum(axis=0),
            "w2": hidden.T @ delta, "b2": delta.sum(axis=0),
            "res_u": sensors.T @ branch_delta, "res_c": branch_delta.sum(axis=0),
            "res_v": residual.T @ delta, "res_b": delta.sum(axis=0),
        }

    def fit(self, inputs, answers, epochs):
        if type(epochs) is not int or epochs not in (1, 3, 5):
            raise ValueError("C residual requires 1, 3 or 5 continuation epochs")
        base, sensors = self.normalized(inputs)
        if not len(base) or answers.shape != (len(base),) or not np.isfinite(answers).all():
            raise ValueError("C residual has invalid training targets")
        target = (answers - self.meta["target_mean"]) / self.meta["target_scale"]
        batch_size = self.meta["batch_size"]
        for _ in range(epochs):
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(base))
            total = 0.
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                loss, gradients = self._loss_grad(base[indices], sensors[indices], target[indices])
                total += loss
                self._adam_step(gradients)
            self.meta["epochs"] += 1
            yield total / len(base)
        self.validate()

    def _adam_step(self, gradients):
        norm = math.sqrt(sum(float(np.sum(value * value)) for value in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError("nonfinite C residual gradient")
        clipping = min(1., 5. / max(norm, 1e-12))
        self.meta["steps"] += 1
        for key, gradient in gradients.items():
            gradient *= clipping
            self.first[key] = .9 * self.first[key] + .1 * gradient
            self.second[key] = .999 * self.second[key] + .001 * gradient**2
            age = self.meta["steps"] - (self.meta["branch_birth_step"] if key in BRANCH_SHAPES else 0)
            first = self.first[key] / (1 - .9**age)
            second = self.second[key] / (1 - .999**age)
            self.params[key] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)


def load_c_checkpoint(path, original_class):
    # Check the bounded archive before considering the alternate format.
    from .checkpoint import checkpoint_metadata

    if checkpoint_metadata(path)["format"] == FORMAT:
        return ConditionResidual.load(path)
    return original_class.load(path)


def run_training(args):
    from baselines import data
    from baselines.model import Model, checkpoint_digest

    from .cmapss_features import cached_cmapss_flatten
    from .checkpoint import BASELINES, inspect, validate_lineage

    if args.profile != "C" or args.epochs not in (1, 3, 5) or args.batch_size not in (128, 256):
        raise ValueError("invalid C residual continuation recipe")
    if not 0 < args.learning_rate <= 1:
        raise ValueError("invalid C residual learning rate")
    path = args.from_baseline or args.resume
    identity = inspect(path, "C")
    if args.from_baseline and identity["sha256"] != BASELINES["C"]:
        raise ValueError("round one requires the official C parent")
    parent = load_c_checkpoint(path, Model)
    flatten = data.flatten
    data.flatten = cached_cmapss_flatten(flatten)
    try:
        train = data.read_dataset(args.train, "regression", [], FEATURE_PATHS)
        validation = data.read_dataset(args.validation, "regression", [], FEATURE_PATHS)
    finally:
        data.flatten = flatten
    if not set(train["ids"]).isdisjoint(validation["ids"]):
        raise ValueError("C training and validation IDs overlap")
    parent_digest = identity["sha256"]
    migration = None
    before = parent.predict(validation["x"])
    if identity["metadata"]["format"] == BASE_FORMAT:
        model = ConditionResidual.migrate(parent, fit_normalizer(train["x"]), parent_digest,
                                          train["sha256"].removeprefix("sha256:"))
        difference = float(np.max(np.abs(model.predict(validation["x"]) - before)))
        inherited = all(np.array_equal(getattr(parent, group)[key], getattr(model, group)[key])
                        for group in ("params", "first", "second") for key in BASE_PARAMETERS)
        inherited = inherited and np.array_equal(parent.mean, model.mean) and np.array_equal(parent.scale, model.scale)
        if not inherited or difference != 0:
            raise ValueError("C residual migration changed parent state or predictions")
        migration = {
            "parent_checkpoint_sha256": "sha256:" + parent_digest,
            "inherited_state_exact": inherited,
            "initial_prediction_max_difference": difference,
            "normalizer_train_sha256": train["sha256"],
        }
    else:
        model = parent
    model.meta.update(learning_rate=args.learning_rate, batch_size=args.batch_size)

    output = Path(args.output)
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    with (output / "history.jsonl").open("x", encoding="utf-8") as stream:
        for loss in model.fit(train["x"], train["y"], args.epochs):
            record = dict(stage_id=args.stage_id, seed=model.meta["seed"], epoch=model.meta["epochs"],
                          step=model.meta["steps"], loss=loss)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    duration = time.monotonic() - started
    checkpoint = output / "checkpoint.npz"
    Model.save(model, checkpoint)
    result = inspect(checkpoint, "C")
    validate_lineage(identity, result, args.epochs, args.epochs * math.ceil(len(train["y"]) / args.batch_size))
    if checkpoint_digest(path) != "sha256:" + parent_digest:
        raise ValueError("C residual continuation parent changed during training")
    after = ConditionResidual.load(checkpoint).predict(validation["x"])
    validation_metrics = {}
    for key, prediction in (("validation_before", before), ("validation_after", after)):
        error = prediction - validation["y"]
        validation_metrics[key] = dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))
    report = {
        "format": "contest.cpu-baseline-report.v1", "profile": "C", "task": "regression",
        "stage_id": args.stage_id, "checkpoint_format": FORMAT, "training_seconds": duration,
        "parent_checkpoint_sha256": "sha256:" + parent_digest,
        "checkpoint_sha256": "sha256:" + result["sha256"],
        "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
        "train_rows": len(train["y"]), "validation_rows": len(validation["y"]),
        "initial_epochs": identity["epochs"], "initial_steps": identity["steps"],
        "final_epochs": result["epochs"], "final_steps": result["steps"],
        "learning_rate": args.learning_rate, "batch_size": args.batch_size, "migration": migration,
        **validation_metrics,
    }
    with (output / "training.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "train", "validation", "output", "stage-id"):
        parser.add_argument("--" + key, required=True)
    continuation = parser.add_mutually_exclusive_group(required=True)
    continuation.add_argument("--from-baseline")
    continuation.add_argument("--resume")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--batch-size", required=True, type=int)
    print(json.dumps(run_training(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
