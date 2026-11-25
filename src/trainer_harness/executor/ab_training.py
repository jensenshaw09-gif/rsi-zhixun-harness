"""Use the official training CLI with one bounded A or B gradient policy."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


A_WEIGHTED_CE = "a_weighted_ce"
B_L2 = "b_l2"
BASELINE = "baseline"


def _class_weights(labels, classes):
    counts = np.bincount(labels, minlength=len(classes))
    if any(counts[classes.index(label)] < 5 for label in ("Acetaldehyde", "Ethanol")):
        return counts, None
    present = counts > 0
    weights = np.zeros(len(classes), dtype=np.float64)
    weights[present] = np.clip(
        np.sqrt(len(labels) / (present.sum() * counts[present])), 0.5, 2.0
    )
    weights /= np.average(weights, weights=counts)
    return counts, weights


def _fit(model, x, y, epochs, *, weights=None, weight_decay=0.0):
    """Keep the baseline's Adam update and epoch-indexed shuffling."""
    if type(epochs) is not int or not 1 <= epochs <= 10000:
        raise ValueError("epochs must be between 1 and 10000")
    x = model.normalized(x)
    if y.shape != (len(x),) or not len(x):
        raise ValueError("target shape mismatch")
    target = y if weights is not None else (
        (y - model.meta["target_mean"]) / model.meta["target_scale"]
    )
    losses = []
    for _ in range(epochs):
        sequence = np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]])
        order = np.random.default_rng(sequence).permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            ids = order[start : start + model.meta["batch_size"]]
            batch, expected = x[ids], target[ids]
            hidden, logits = model.forward(batch)
            if weights is not None:
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                positions = np.arange(len(ids))
                batch_weights = weights[expected]
                log_probabilities = np.log(np.maximum(probabilities[positions, expected], 1e-300))
                loss_sum -= float(np.sum(log_probabilities * batch_weights))
                probabilities[positions, expected] -= 1
                delta = probabilities * (batch_weights / len(ids))[:, None]
            else:
                error = logits[:, 0] - expected
                loss_sum += float(np.sum(error ** 2))
                delta = (2 * error / len(ids))[:, None]
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
            if weight_decay:
                for name in ("w1", "w2"):
                    gradients[name] += weight_decay * model.params[name]
                    loss_sum += len(ids) * weight_decay * float(np.sum(model.params[name] ** 2)) / 2
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("nonfinite gradient")
            model.meta["steps"] += 1
            step = model.meta["steps"]
            for name, gradient in gradients.items():
                gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = .9 * model.first[name] + .1 * gradient
                model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
                first = model.first[name] / (1 - .9 ** step)
                second = model.second[name] / (1 - .999 ** step)
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
            if not all(np.all(np.isfinite(value)) for value in model.params.values()):
                raise ValueError("nonfinite model state")
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(x))
    model.validate()
    return losses


def main():
    # The official CLI owns resume, feature handling, scoring, and artifacts.
    from baselines import train

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--training-policy", required=True, choices=(A_WEIGHTED_CE, B_L2))
    args, official_args = parser.parse_known_args()
    official_model = train.Model
    official_train = train.train_run
    evidence = {"requested": args.training_policy}

    class PolicyModel(official_model):
        def fit(self, x, y, epochs):
            if args.training_policy == B_L2:
                if self.meta["profile"] != "B" or self.meta["task"] != "regression":
                    raise ValueError("B L2 requires the official B regression profile")
                evidence.update(applied=B_L2, weight_decay=1.0)
                return _fit(self, x, y, epochs, weight_decay=1.0)

            if self.meta["profile"] != "A" or self.meta["task"] != "classification":
                raise ValueError("weighted cross entropy requires the official A classification profile")
            classes = self.meta["classes"]
            if y.shape != (len(x),) or not len(y) or np.any(y < 0) or np.any(y >= len(classes)):
                raise ValueError("invalid training class labels")
            counts, weights = _class_weights(y, classes)
            evidence["class_counts"] = dict(zip(classes, counts.tolist()))
            if weights is None:
                evidence.update(applied=BASELINE, reason="insufficient_acetaldehyde_or_ethanol")
                return super().fit(x, y, epochs)
            evidence.update(applied=A_WEIGHTED_CE, class_weights=dict(zip(classes, weights.tolist())))
            return _fit(self, x, y, epochs, weights=weights)

    def train_run(profile, train_path, validation_path, output, **kwargs):
        if not kwargs.get("resume"):
            raise ValueError("gradient policies require a parent checkpoint")
        report = official_train(profile, train_path, validation_path, output, **kwargs)
        report["training_policy"] = evidence
        path = Path(output) / "training.json"
        staged = path.with_suffix(".tmp")
        with staged.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        staged.replace(path)
        return report

    train.Model = PolicyModel
    train.train_run = train_run
    sys.argv[1:] = official_args
    train.main()


if __name__ == "__main__":
    main()
