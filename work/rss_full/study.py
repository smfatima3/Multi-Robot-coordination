"""Fixed-demand RWARE experiments. Run from the root with python work/rss_full/study.py."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import active

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "deadline_rss_v2"
sys.path.insert(0, str(BASE))
import sim
from gates import admit
from radio import Radio, SLOTS, BLANK

MODEL = json.loads((BASE / "model.json").read_bytes())
START = {4: 4100000, 5: 4200000, 7: 4400000, 8: 4500000, 9: 4600000}
BUDGETS = (0.5, 1, 2, 4, 8, 20)
LOADS = (50, 32, 22, 13)


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def manifest():
    paths = [HERE / name for name in ("protocol.md", "study.py", "active.py", "active.md")]
    paths.extend([BASE / name for name in ("model.json", "gates.py", "sim.py")])
    paths.extend([HERE.parent / "continuous_transfer" / name for name in ("episode.py", "radio.py")])
    paths.extend([HERE.parent / "privacy_diagnosis" / name for name in ("run.py", "shelf_radio.py", "protocol.json", "heldout_layout.txt")])
    paths.extend([HERE.parent / "warehouse_colab_pilot" / name for name in ("ownership.py", "ownership_protocol.json")])
    paths.extend([HERE.parents[1] / "outputs" / name for name in ("RSS_four_robot_dispatch_pilot.ipynb", "RSS_four_robot_dispatch_pilot_evidence.zip")])
    files = {p.relative_to(HERE.parents[1]).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n") if p.suffix != ".zip" else p.read_bytes()) for p in paths}
    packages = {k: version(k) for k in ("rware", "numpy", "gymnasium", "networkx", "PyYAML")}
    return {"files": files, "packages": packages, "python": sys.version.split()[0]}


def workload(seed, period, raw, layout):
    if period in (13, 22):
        return sim.make_jobs(seed, "moderate" if period == 22 else "peak", raw, layout)
    releases = [0] * 4 + list(range(period, 500, period))
    streams = np.random.SeedSequence([seed, 415903]).spawn(3)
    ids, deadlines, racks = [np.random.default_rng(s) for s in streams]
    n = len(releases)
    shelves = racks.choice(raw.shelfs, n, replace=False)
    return [dict(id=int(k), release=t, due=t+int(w), owner=layout.owners[s.x, s.y],
                 shelf=s.id, completion=-1)
            for k, t, w, s in zip(ids.permutation(n), releases, deadlines.choice([60, 100, 140], n), shelves)]


def obscure(patches, fields, block, positions, indices, local):
    if fields is None:
        return patches
    result = []
    for i, (view, occupied) in enumerate(patches):
        keep = fields[block, i]
        visible = {p: v for p, v in view.items() if (local and p == positions[i]) or keep[indices[p]]}
        result.append((visible, occupied))
    return result


class Dispatch:
    """One-step reservations use the actual dispatcher target, never the request ledger."""
    def __init__(self, base, locked):
        self.base = base
        self.locked = locked
        self.targets = []
        self.metrics = Counter()

    def choose(self, robot, candidates, pos, t):
        if self.locked:
            free = [p for p in candidates if p not in self.targets]
            self.metrics["blocked_candidates"] += len(candidates) - len(free)
            candidates = free
        target = self.base.choose(robot, candidates, pos, t) if candidates else None
        if target is not None:
            self.metrics["duplicates"] += int(target in self.targets)
            self.metrics["targets"] += 1
            self.targets.append(target)
        return target


def broadcast(radio, poses, carrying, patches, tickets, t, arm, schedule, eps, used, stats):
    catalogs = [radio._catalog(i, poses) for i in range(4)]
    if schedule == "every":
        senders, queries = set(range(4)), 0
    else:
        senders, queries = active.choose(schedule, t, catalogs, radio.owners, poses, radio.racks, tickets, used)
    stats["queries"] += queries
    rows = []
    for i, pos in enumerate(poses):
        visible = {k for c in catalogs for k in c if radio.owners[k] == i}
        distance = min((abs(pos[0]-radio.racks[k][0])+abs(pos[1]-radio.racks[k][1]) for k in visible), default=-1)
        due, key = min(((due, key) for key, owner, due in tickets if owner == i and due > t), default=(-1, -1))
        features = dict(known=int(bool(radio.memory[i])), slack=due-t if key >= 0 else -1,
                        distance=distance, capacity=len(visible), eligible=bool(visible and not carrying[i]), focal=key)
        opened = admit("all" if arm == "truth" else arm, features, MODEL, 0, t, i)
        rows.append([t, i, key if due <= 500 else -1, int(features["eligible"]), int(opened)])
    _, _, clean, _, checked = radio.slot(poses, carrying, patches, t)
    assert checked == catalogs
    incoming = [set() for _ in range(4)]
    for i in sorted(senders):
        used[i] += 1
        truth = clean[i]
        code = truth
        keep, alt = radio.slot_coins[SLOTS.index(t), i]
        if arm != "truth" and keep >= math.exp(eps) / (math.exp(eps) + len(catalogs[i])):
            alternatives = [k for k in (BLANK,) + catalogs[i] if k != truth]
            code = alternatives[int(alt * len(alternatives))]
        stats["packets"] += 1
        stats["truth_matches"] += int(code == truth)
        stats["positive_truth"] += int(truth != BLANK)
        stats["positive_matches"] += int(code == truth and truth != BLANK)
        if code != BLANK:
            incoming[radio.owners[code]].add(radio.racks[code])
    for i, row in enumerate(rows):
        row.append(len(incoming[i]))
        if not row[4]:
            incoming[i].clear()
    return incoming, rows


def rollout(seed, period, arm, *, peer=100, local=100, rule="assigned", budget=20, schedule="every", trace=False):
    ns, robot_type, counts = sim.previous.frozen_components()
    env = ns["gym"].make("rware-small-4ag-v2", disable_env_checker=True,
        observation_type=ns["ObservationType"].DICT, reward_type=ns["RewardType"].GLOBAL,
        sensor_range=2, request_queue_size=4, max_steps=500, max_inactivity_steps=500,
        normalised_coordinates=False, msg_bits=0)
    try:
        env.reset(seed=seed)
        raw = env.unwrapped
        geo = ns["Layout"](raw.highways.copy(), raw.goals)
        initial = sim.fingerprint([sim.previous.map_text(raw), raw.grid.tolist(), [a.dir.value for a in raw.agents]])
        jobs = workload(seed, period, raw, geo)
        offered = sim.fingerprint(jobs)
        by_shelf = {j["shelf"]: j for j in jobs}
        waiting, tickets = deque(), []
        queue = sim.ExternalQueue()
        raw.request_queue = queue
        ref = ns["Dispatch"](False)
        ref.counts[:] = counts
        dispatch = Dispatch(ref, rule == "reserved")
        robots = [robot_type(i, geo) for i in range(4)]
        for robot in robots:
            robot.dispatch = dispatch
        radio = Radio(geo, seed + 281703)
        streams = np.random.SeedSequence([seed, 905782]).spawn(2)
        local_field, peer_field = [np.random.default_rng(s).random((25, 4, 80)) < rate / 100 if rate < 100 else None
                                   for s, rate in zip(streams, (local, peer))]
        next_job = 0
        used = [0] * 4
        cap = len(SLOTS) if schedule == "every" else active.CAP
        eps = budget / cap
        actions = bytearray()
        readings = []
        obs = None
        stats = dispatch.metrics
        for t in range(500):
            while next_job < len(jobs) and jobs[next_job]["release"] == t:
                job = jobs[next_job]
                waiting.append(job)
                tickets.append((job["id"], job["owner"], job["due"]))
                next_job += 1
            if waiting and len(queue) < 4:
                while waiting and len(queue) < 4:
                    queue.append(raw.shelfs[waiting.popleft()["shelf"] - 1])
                obs = tuple(raw._make_obs(a) for a in raw.agents)
            original = [ns["read_patch"](o, geo) for o in obs]
            poses = [tuple(map(int, o["self"]["location"])) for o in obs]
            views = obscure(original, local_field, t//20, poses, radio.indices, True)
            radio.observe(views, t)
            incoming = [set() for _ in range(4)]
            rows = []
            if t in SLOTS:
                peer_views = obscure(original, peer_field, t//20, poses, radio.indices, False)
                carrying = [bool(o["self"]["carrying_shelf"][0]) for o in obs]
                incoming, rows = broadcast(radio, poses, carrying, peer_views, tickets, t, arm, schedule, eps, used, stats)
            dispatch.targets.clear()
            step = [0] * 4
            for offset in range(4):
                i = (offset + t) % 4 if rule == "reserved" else offset
                view, occupied = views[i]
                if rows and trace:
                    assert rule == "assigned"
                    shadow = copy(robots[i])
                    shadow.dispatch = ref
                    alt, _ = sim.recorded_decision(shadow, obs[i], views[i], set(), t)
                    target, step[i] = sim.recorded_decision(robots[i], obs[i], views[i], incoming[i], t)
                    assert incoming[i] or alt == target
                    rows[i].extend([radio.indices.get(alt, -1), radio.indices.get(target, -1)])
                else:
                    mode = "assigned" if rule == "assigned" else "unrestricted_local"
                    step[i] = robots[i].decide(obs[i], view, occupied, incoming[i], mode, t)
            readings.extend(rows)
            actions.extend(step)
            before = {s.id for s in queue}
            obs, reward, term, trunc, _ = env.step(tuple(step))
            assert (term or trunc) == (t == 499)
            assert all(r == len(queue.served) for r in reward)
            assert before - {s.id for s in queue} == set(queue.served)
            for sid in queue.served:
                job = by_shelf[sid]
                assert job["release"] <= t and job["completion"] < 0
                job["completion"] = t + 1
                tickets.remove((job["id"], job["owner"], job["due"]))
            queue.served.clear()
        assert len(by_shelf) == len(jobs) == next_job and len(readings) == 20
        assert max(used) <= cap and sum(used) == stats["packets"]
        assert rule != "reserved" or stats["duplicates"] == 0
        due = [j for j in jobs if j["due"] <= 500]
        return dict(initial=initial, offered=offered, actions=digest(actions),
                    completions=[j["completion"] for j in jobs], slots=readings, sent=used,
                    volume=sum(j["completion"] >= 0 for j in jobs), due=len(due),
                    on=sum(0 <= j["completion"] <= j["due"] for j in due),
                    max_charge=max(used)*eps if arm != "truth" else None, **stats)
    finally:
        env.close()


def conditions(study, period):
    if study == 4:
        for peer in (25, 100):
            for local in (25, 100):
                for arm in ("masked", "truth", "all", "local", "proposed"):
                    yield f"p{peer}_l{local}_{arm}", period, arm, dict(peer=peer, local=local, trace=True)
    if study == 5:
        for load in LOADS:
            for arm in ("masked", "truth", "all", "proposed"):
                yield f"d{load}_{arm}", load, arm, {}
    if study == 7:
        for rule in ("assigned", "pooled", "reserved"):
            for arm in ("masked", "truth", "all"):
                yield f"{rule}_{arm}", period, arm, dict(rule=rule)
    if study == 8:
        for arm in ("masked", "truth"):
            yield arm, period, arm, {}
        for budget in BUDGETS:
            for arm in ("all", "proposed"):
                yield f"b{budget}_{arm}", period, arm, dict(budget=budget)
    if study == 9:
        yield "masked", period, "masked", dict(budget=4)
        for schedule in ("every", *active.MODES):
            yield schedule, period, "all", dict(schedule=schedule, budget=4)


def block(task):
    study, index, lock = task
    seed = START[study] + index
    period = (22, 13)[index % 2]
    results = {}
    offered = {}
    for name, load, arm, options in conditions(study, period):
        out = rollout(seed, load, arm, **options)
        assert offered.setdefault(load, out["offered"]) == out["offered"]
        results[name] = out
    assert len({o["initial"] for o in results.values()}) == 1
    if study == 4:
        for local in (25, 100):
            low, high = [results[f"p{p}_l{local}_masked"] for p in (25, 100)]
            assert low["actions"] == high["actions"] and low["completions"] == high["completions"]
    return dict(study=study, seed=seed, period=period if study != 5 else None, lock=lock, arms=results)


def check():
    for n, arm in enumerate(("masked", "all", "local", "proposed")):
        seed = 9900100 + n
        ref = sim.simulate(seed, "original", "moderate", "original", arm, MODEL)
        new = rollout(seed, 22, arm, trace=True)
        assert new["actions"] == ref["actions_hash"] and new["offered"] == ref["workload_hash"]
        assert new["completions"] == [j["completion"] for j in ref["jobs"]]
    print("Full-visibility replay matched the v2 simulator in four independent development runs.", flush=True)


def run(study, pool, key):
    path = HERE / "receipts" / f"e{study}"
    path.mkdir(exist_ok=True, parents=True)
    n = 128 if study == 4 else 64
    pending = []
    for i in range(n):
        f = path / f"{START[study]+i}.json.gz"
        if not f.exists():
            pending.append((study, i, key))
        else:
            old = json.loads(gzip.decompress(f.read_bytes()))
            assert old["lock"] == key and old["seed"] == START[study]+i
    print(f"E{study}: {len(pending)} pending, {n} planned", flush=True)
    start = time.monotonic()
    for count, result in enumerate(pool.map(block, pending), 1):
        f = path / f"{result['seed']}.json.gz"
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(encode(result), compresslevel=5, mtime=0))
        tmp.replace(f)
        if count == 1 or count % 8 == 0 or count == len(pending):
            print(f"E{study}: {count}/{len(pending)} new starts in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--studies", type=int, nargs="+", choices=list(START), default=list(START))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        current = manifest()
        lockfile = HERE / "lock.json"
        if lockfile.exists():
            assert json.loads(lockfile.read_bytes()) == current, "Inputs differ from the frozen study"
        else:
            lockfile.write_bytes(encode(current))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for study in args.studies:
                run(study, pool, digest(encode(current)))
