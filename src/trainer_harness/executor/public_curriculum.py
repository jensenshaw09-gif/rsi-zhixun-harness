"""Stage a full public training release by complete remaining-life sequences."""

from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path


# Only profiles for which the official complete release and ordered curriculum
# have been verified. A smaller or already-staged release goes through unchanged.
_FULL_RELEASE_ROWS = {"B": 7032, "C": 113089}
_STAGES = 10
_C_SEQUENCE_COUNT = 496
_C_WINDOW_STAGE = 9


def _countdown_sequences(path, manifest):
    sequences, sequence = [], []
    digest = sha256()
    previous = None
    with Path(path).open("rb") as stream:
        for line in stream:
            digest.update(line)
            value = json.loads(line)["answer"]
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or value != int(value) or (previous is not None and previous != value + 1)):
                return None
            sequence.append(line)
            previous = value
            if value == 0:
                if len(sequence) < 2:
                    return None
                sequences.append(sequence)
                sequence = []
                previous = None

    if sequence or len(sequences) < 2:
        return None
    if sum(map(len, sequences)) != manifest["rows"] or digest.hexdigest() != manifest["sha256"]:
        raise ValueError("public training release does not match its manifest")
    return sequences


def curriculum_training(dataset, original_manifest, destination, round_index):
    """Select an ordered training prefix using only disclosed training answers.

    Each verified complete, chronological failure countdown supplies rows in
    original order. A fair rotation fills each stage and appends each sequence's
    newly allocated rows in source-sequence order before the next stage.
    """
    full_rows = _FULL_RELEASE_ROWS.get(dataset)
    if full_rows is None or original_manifest["rows"] != full_rows or not 1 <= round_index <= _STAGES:
        return original_manifest
    sequences = _countdown_sequences(original_manifest["path"], original_manifest)
    if sequences is None:
        return original_manifest
    if dataset == "C":
        if len(sequences) != _C_SEQUENCE_COUNT:
            return original_manifest
        # The full C release can supply a fixed chronological training window.
        # Its order uses public sequence positions, not archived engine identities.
        end_stage = _C_WINDOW_STAGE
        curriculum = "cycle_balanced_public_window"
    else:
        end_stage = round_index
        curriculum = "balanced_complete_countdowns"

    allocated = [0] * len(sequences)
    active = deque(range(len(sequences)))
    count = 0
    digest = sha256()
    with Path(destination).open("xb") as output:
        for stage in range(1, end_stage + 1):
            previous = allocated.copy()
            target = full_rows * stage // _STAGES
            while count < target:
                index = active.popleft()
                allocated[index] += 1
                if allocated[index] < len(sequences[index]):
                    active.append(index)
                count += 1
            for sequence, start, end in zip(sequences, previous, allocated, strict=True):
                for line in sequence[start:end]:
                    output.write(line)
                    digest.update(line)

    return dict(original_manifest, path=str(destination), rows=count, sha256=digest.hexdigest(),
                curriculum=curriculum, released_rows=full_rows,
                released_train_sha256=original_manifest["sha256"])
