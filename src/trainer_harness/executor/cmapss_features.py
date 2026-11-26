"""Reuse the official C-MAPSS feature paths across rows with the frozen shape."""

import math


def cached_cmapss_flatten(official_flatten):
    # The official flatten order is lexicographic by object key.
    example = {"sensors": [0] * 21, "settings": [0] * 3}
    paths, _ = official_flatten(example)

    def flatten(inputs):
        if isinstance(inputs, dict) and len(inputs) == 2:
            sensors, settings = inputs.get("sensors"), inputs.get("settings")
            if isinstance(sensors, list) and len(sensors) == 21 and isinstance(settings, list) and len(settings) == 3:
                values = sensors + settings
                if all(type(value) in (int, float) and math.isfinite(value) for value in values):
                    return paths, [float(value) for value in values]
        return official_flatten(inputs)

    return flatten


def main():
    # This wrapper runs in the isolated trainer subprocess. The official trainer
    # still owns model loading, optimizer steps, artifacts and its CLI contract.
    from baselines import data, train

    data.flatten = cached_cmapss_flatten(data.flatten)
    train.main()


if __name__ == '__main__':
    main()
