"""Exact decision-layer expectations for the fixed four-rack design; reads no rollouts."""
import itertools
import json
from collections import defaultdict
from fractions import Fraction


RACKS = range(4)
VECTORS = [tuple(int(j == rack) for j in range(3)) for rack in RACKS]
CHANNELS = ("private", "masked", "clean", "unrelated")


def choose(cue, received, channel, rank):
    prior = [12 if k == cue else 1 for k in RACKS]
    scores = []
    for k, truth in enumerate(VECTORS):
        probability = prior[k]
        if channel == "clean":
            probability *= int(received == truth)
        elif channel != "masked":
            # Under independent binary randomized response, all possible bit
            # vectors have the common denominator 5^3 conditional on truth.
            probability *= 4 ** sum(a == b for a, b in zip(received, truth))
        scores.append(probability)
    return max(rank, key=scores.__getitem__)


def model(condition):
    counts = {arm: defaultdict(int) for arm in CHANNELS}
    total = 0
    for truth, label, donor, rank in itertools.product(RACKS, RACKS, RACKS, itertools.permutations(RACKS)):
        local = label if condition == "local80" else None
        masked = choose(local, None, "masked", rank)
        for flips in itertools.product((0, 1), repeat=3):
            weight = (12 if truth == label else 1) * 4 ** (3 - sum(flips))
            private = tuple(a ^ b for a, b in zip(VECTORS[truth], flips))
            unrelated = tuple(a ^ b for a, b in zip(VECTORS[donor], flips))
            messages = (private, None, VECTORS[truth], unrelated)
            total += weight
            for name, received in zip(CHANNELS, messages):
                target = choose(local, received, name, rank)
                counts[name]["correct_first_target"] += weight * (target == truth)
                counts[name]["target_changed_from_masked"] += weight * (target != masked)
                counts[name]["changed_wrong_to_right"] += weight * (masked != truth and target == truth)
                counts[name]["changed_right_to_wrong"] += weight * (masked == truth and target != truth)
    assert total == 4 * 15 * 4 * 24 * 125
    result = {}
    for name in CHANNELS:
        result[name] = {metric: {"fraction": str(Fraction(value,total)), "probability": value/total}
                        for metric,value in counts[name].items()}
    return result


if __name__ == "__main__":
    print(json.dumps({condition: model(condition) for condition in ("peer_only", "local80")}, indent=2))
