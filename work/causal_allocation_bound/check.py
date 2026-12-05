"""Verify an exact causal-dispatch allocation example against saved physical paths."""
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "protocol.json").read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def success(cap):
    return 1 / (1 + math.exp(-cap))


def slope(cap):
    q = math.exp(-cap)
    return q / (1 + q) ** 2


def path_measurements():
    path = ROOT / SPEC["physical_paths"]
    assert fingerprint(path) == SPEC["physical_paths_sha256"]
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = {}
    for row in rows:
        key = (row["distance"], row["scout_side"], row["heading"])
        b, a = int(row["request"]), int(row["first_target"])
        index = (b, a)
        case = cases.setdefault(key, {})
        assert index not in case
        assert int(row["delivered"]) == 1 and int(row["correct_first_target"]) == int(a == b)
        assert int(row["on_time"]) == int(a == b)
        elapsed = int(row["delivery_time"])
        assert elapsed == int(row["restricted_time"]) == len(row["actions"].split())
        case[index] = (elapsed, row["receiver_obs_sha256"])
    costs = []
    for case in cases.values():
        assert len(case) == 4 and len({v[1] for v in case.values()}) == 1
        right, wrong = case[0, 0][0], case[0, 1][0]
        assert right == case[1, 1][0] < case[1, 0][0] == wrong
        costs.append([right, wrong])
    assert len(rows) == 48 and len(costs) == 12
    return [statistics.mean(x) for x in zip(*costs)]


def optimal_caps(epsilon, n, high, low):
    # The derivative with respect to the common ordinary cap has the sign of
    # low*p'(ordinary) - high*p'(urgent), where urgent=epsilon-(n-1)*ordinary.
    if low * slope(0) <= high * slope(epsilon):
        return epsilon, 0.0
    left, right = 0.0, epsilon / n
    for _ in range(80):
        ordinary = (left + right) / 2
        urgent = epsilon - (n - 1) * ordinary
        if low * slope(ordinary) > high * slope(urgent):
            left = ordinary
        else:
            right = ordinary
    ordinary = (left + right) / 2
    return epsilon - (n - 1) * ordinary, ordinary


def exhaustive_dp(epsilons):
    # For coordinatewise randomized response, check all initial bits and
    # transcripts, then maximize over arbitrary whole-stream replacements.
    bits = list(itertools.product((0, 1), repeat=len(epsilons)))
    max_loss = 0.0
    for transcript in bits:
        probabilities = []
        for private in bits:
            lp = sum(-math.log1p(math.exp(-e)) - (0 if x == y else e)
                     for e, x, y in zip(epsilons, private, transcript))
            probabilities.append(lp)
        max_loss = max(max_loss, max(probabilities) - min(probabilities))
    return max_loss


def run():
    n = SPEC["chronological_opportunities"]
    correct_time, error_time = path_measurements()
    results = []
    for low in (SPEC["ordinary_weight"], 0):
        high = SPEC["urgent_weight"]
        norm = high + (n - 1) * low
        for e in SPEC["budgets_pure_epsilon"]:
            hi_cap, lo_cap = optimal_caps(e, n, high, low)
            equal = success(e / n)
            optimum = (high * success(hi_cap) + (n - 1) * low * success(lo_cap)) / norm
            assert optimum >= equal and (e == 0 or optimum > equal)
            assert math.isclose(hi_cap + (n - 1) * lo_cap, e, abs_tol=1e-12)
            for role in range(n):
                caps = [hi_cap if t == role else lo_cap for t in range(n)]
                assert math.isclose(exhaustive_dp(caps), e, rel_tol=1e-12, abs_tol=1e-12)
            for i in range(1001):
                ordinary = e / n * i / 1000
                urgent = e - (n - 1) * ordinary
                assert (high * success(urgent) + (n - 1) * low * success(ordinary)) / norm <= optimum + 1e-14
            # Exhaust five chronological allocations on a 15-unit simplex,
            # including its uniform optimum, as an independent Jensen check.
            grid_best = 0
            for cuts in itertools.combinations(range(15+n-1), n-1):
                dividers = (-1, *cuts, 15+n-1)
                fractions = [b-a-1 for a,b in zip(dividers,dividers[1:])]
                assert sum(fractions) == 15
                grid_best = max(grid_best, statistics.mean(success(e * x/15) for x in fractions))
            assert math.isclose(grid_best,equal,abs_tol=1e-12)
            def elapsed(p):
                return correct_time * p + error_time * (1 - p)
            results.append(dict(ordinary_weight=low, urgent_weight=high, epsilon=e,
                                fixed_chronological_accuracy=equal, adaptive_weighted_accuracy=optimum,
                                urgent_cap=hi_cap, ordinary_cap=lo_cap,
                                optimal_chronological_weighted_steps=elapsed(equal), adaptive_weighted_steps=elapsed(optimum),
                                fixed_public_role_weighted_steps=elapsed(optimum),
                                reduction_from_chronological_steps=elapsed(equal)-elapsed(optimum),
                                adaptive_urgent_steps=elapsed(success(hi_cap)),
                                adaptive_ordinary_steps=elapsed(success(lo_cap)),
                                adaptive_unweighted_mean_steps=elapsed((success(hi_cap)+(n-1)*success(lo_cap))/n)))
    return dict(source_hashes={p.name:fingerprint(p) for p in (Path(__file__),HERE/"protocol.json",ROOT/SPEC["physical_paths"])},
                opportunities=n, actual_heldout_trajectories=48, new_physical_rollouts=0, geometry_blocks=12,
                correct_mean_steps=correct_time, wrong_mean_steps=error_time, weighted_results=results,
                validation="Whole-stream privacy loss exhaustively checked for 32 order vectors and 32 outputs per urgency position, cap regime and epsilon; chronological simplex and adaptive one-dimensional objective independently grid-checked. Scores are exact finite-design expectations up to numerical precision.")


if __name__ == "__main__":
    assert __debug__
    report = run()
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["weighted_results"],indent=2))
