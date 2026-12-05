"""Incoming report decisions based on role-level public timing and own observations."""
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
import hashlib
import math
import random


SLACK_CUTS = (20, 50, 85)
DIST_CUT = 8
CANDIDATE_CUT = 4
PLANNER_SAMPLES = 96
SEARCH_MEANS = (18, 36, 72)
PLANNER_COSTS = (0.9, 1.3)


def active(f):
    return bool(f["eligible"]) and int(f["focal"]) >= 0


def _group(f):
    known = int(bool(f["known"]))
    time_band = bisect_right(SLACK_CUTS, int(f["slack"]))
    distance = int(int(f["distance"]) > DIST_CUT)
    many = int(int(f["capacity"]) >= CANDIDATE_CUT)
    return (f"{known}", f"{known}/{time_band}", f"{known}/{time_band}/{distance}",
            f"{known}/{time_band}/{distance}/{many}")


def _estimate(f, model, kind):
    if not active(f):
        return -1.0 if kind == "uplift" else 0.0
    tree = model[kind]
    keys = _group(f)
    return next((float(tree[key]) for key in reversed(keys) if key in tree), float(tree["*"]))


def score(features, model):
    """Conditional receive-minus-omit difference in on-time probability."""
    return _estimate(features, model, "uplift")


@lru_cache(maxsize=16000)
def _plan(slack, distance, capacity, known, search_mean, movement_cost):
    # Sample a shared world for the receive and omit continuations. Simulated
    # times advance through rediscovery/search, rack travel, pickup, and return.
    # The cache key contains public/local inputs only. A common random stream
    # across states reduces simulation noise when ranking marginal values.
    rng = random.Random(5980471)
    gain = 0
    for _ in range(PLANNER_SAMPLES):
        search = 0 if known else 1 + rng.expovariate(1 / search_mean)
        current_rack_dist = rng.randint(1, 13) if known else rng.randint(1, 9)
        eta_goal = rng.randint(4, 18) * movement_cost + 2
        omit_time = search + current_rack_dist * movement_cost + eta_goal
        # One focal rack uniformly placed among the receiver's twenty racks.
        # A visible focal report competes with other owners' requests at sender.
        true_report = rng.random() < min(capacity / 20, 1) * .72
        alphabet = min(max(capacity * 4, 1), 24) + 1
        retain = math.exp(4) / (math.exp(4) + alphabet - 1)
        peer_correct = true_report and rng.random() < retain
        other_report = rng.random() < (.1 + (1 - retain) * .6)
        peer_route = (distance + rng.randint(0, 3)) * movement_cost + eta_goal
        if peer_correct:
            use_time = min(omit_time, peer_route) if known else peer_route
        elif other_report and not known:
            # A plausible wrong report consumes a trip before local recovery.
            use_time = omit_time + distance * movement_cost
        else:
            use_time = omit_time
        gain += int(use_time <= slack) - int(omit_time <= slack)
    return gain / PLANNER_SAMPLES


def _planner(f, search_mean, movement_cost):
    if not active(f):
        return -1.0
    slack = min(140, max(0, round(int(f["slack"]) / 5) * 5))
    distance = min(16, max(1, int(f["distance"])))
    capacity = min(20, max(1, int(f["capacity"])))
    return _plan(slack, distance, capacity, bool(f["known"]), int(search_mean), float(movement_cost))


def simple_score(arm, features, model):
    if arm == "local":
        return float(not bool(features["known"]))
    if not active(features):
        return -2.0 if arm != "urgent" else -1e8
    if arm == "urgent":
        return -float(features["slack"])
    if arm == "lateness":
        return _estimate(features, model, "risk")
    if arm == "planner":
        return _planner(features, *model["planner_params"])
    if arm in ("proposed", "clean"):
        return score(features, model)
    raise ValueError(arm)


def admit(arm, features, model, seed, t, i):
    if arm == "masked" or not features["eligible"]:
        return False
    if arm == "all":
        return True
    if arm == "local":
        return not bool(features["known"])
    if not active(features):
        return False
    if arm == "random":
        # This reading coin is independent of sender randomization, shelf state
        # and the current payload. Only jobs with actionable public deadlines enter.
        coin = hashlib.sha256(f"reading-control-v1|{seed}|{t}|{i}".encode()).digest()
        return int.from_bytes(coin[:8], "big") / (1 << 64) < model["coverage_focal"]
    if arm in ("proposed", "clean"):
        return score(features, model) >= model["threshold"]
    if arm in ("planner", "urgent"):
        return simple_score(arm, features, model) >= model[arm + "_threshold"]
    raise ValueError(arm)


def _shrink(features, values, prior, pseudocount):
    # Unique keys at each depth allow independent pooling within each parent.
    groups = defaultdict(lambda: [0, 0.0])
    for f, value in zip(features, values):
        for key in _group(f):
            groups[key][0] += 1
            groups[key][1] += value
    tree = {"*": (sum(values) + pseudocount * prior) / (len(values) + pseudocount)}
    for key in sorted(groups, key=lambda k: (k.count("/"), k)):
        n, total = groups[key]
        parent = key.rsplit("/", 1)[0] if "/" in key else "*"
        tree[key] = (total + pseudocount * tree[parent]) / (n + pseudocount)
    return tree


def _cut(scores, values, default):
    # Among thresholds with at least 15% exposure in each group, maximize
    # empirical net benefit per opportunity. Resolve ties by proximity to 50%
    # coverage. A constant score deliberately fails to discriminate.
    minimum = max(1, math.ceil(.15 * len(scores)))
    best, selected = None, default
    groups = defaultdict(lambda: [0, 0])
    for s, y in zip(scores, values):
        groups[s][0] += 1
        groups[s][1] += y
    n, net = 0, 0
    for s in sorted(groups, reverse=True):
        size, gain = groups[s]
        n += size
        net += gain
        if min(n, len(scores) - n) >= minimum:
            key = (net, -abs(n - len(scores) / 2), s)
            if best is None or key > best:
                best, selected = key, s
    return float(selected)


def fit(rows):
    """Fit on development forks only. Rows contain 'effect' and optional 'baseline_late'."""
    raw = list(rows)
    obs = [(r.get("features", r), r) for r in raw]
    records = [(f, r) for f, r in obs if active(f)]
    if not records:
        raise ValueError("No eligible development forks with a predesignated focal request")
    features = [f for f, _ in records]
    effects = [int(r["effect"]) for _, r in records]
    if not set(effects) <= {-1, 0, 1}:
        raise ValueError("Focal outcome must be a binary matched difference")
    risk_records = [(f, int(r["baseline_late"])) for f, r in records if "baseline_late" in r]
    if any(v not in (0, 1) for _, v in risk_records):
        raise ValueError("baseline_late must be a binary masked deadline failure")
    risks = _shrink([f for f, _ in risk_records], [v for _, v in risk_records], .5, 8)
    model = dict(uplift=_shrink(features, effects, 0, 16), risk=risks,
                 n_development_focal=len(features), n_development_lateness=len(risk_records),
                 feature_names=["known", "slack", "distance", "capacity"],
                 slack_cuts=list(SLACK_CUTS), distance_cut=DIST_CUT, capacity_cut=CANDIDATE_CUT,
                 planner_samples=PLANNER_SAMPLES)
    candidates = []
    for mean in SEARCH_MEANS:
        for cost in PLANNER_COSTS:
            predicted = [_planner(f, mean, cost) for f in features]
            loss = sum((s-y)**2 for s, y in zip(predicted, effects)) / len(effects)
            candidates.append((loss, mean, cost))
    loss, mean, cost = min(candidates)
    model.update(planner_params=[mean, cost], planner_fit_mse=loss)
    scores = [score(f, model) for f in features]
    model["threshold"] = _cut(scores, effects, 1e-10)
    model["coverage_focal"] = sum(s >= model["threshold"] for s in scores) / len(scores)
    model["random_rate"] = model["coverage_focal"]
    for name, default in (("urgent", -60), ("planner", 1e-10)):
        values = [simple_score(name, f, model) for f in features]
        model[name + "_threshold"] = _cut(values, effects, default)
    return model


def select_competitor(rows):
    """Use validation shifts only. Aggregate native numerator and due-job denominator."""
    totals = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        if row["arm"] in ("local", "urgent", "random", "planner"):
            sums = totals[row["arm"]]
            for i, key in enumerate(("timely", "due", "total")):
                sums[i] += int(row[key])
    if set(totals) != {"local", "urgent", "random", "planner"} or any(v[1] <= 0 for v in totals.values()):
        raise ValueError("Matched validation evidence required for every competing gate")
    return max(sorted(totals), key=lambda k: (totals[k][0]/totals[k][1], totals[k][2]))
