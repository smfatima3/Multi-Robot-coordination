"""Run one matched continuous RWARE episode and retain decision and delivery traces."""

from copy import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from radio import Radio, SLOTS


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "privacy_diagnosis"
sys.path.insert(0, str(PREVIOUS))
_spec = importlib.util.spec_from_file_location("frozen_privacy_diagnosis", PREVIOUS / "run.py")
previous = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(previous)

ALLOWED = {
    "masked": (),
    "private_known": (1,), "private_need": (2,), "private_all": (1, 2),
    "clean_known": (1,), "clean_need": (2,), "clean_all": (1, 2),
}
SIGNAL_KEYS = (
    "class", "local_count", "local_true", "clean_opportunity", "received",
    "target_changed", "action_changed", "actual_target", "shadow_target",
    "actual_action", "shadow_action", "clean_code", "private_code", "catalog_size",
    "clean_available_true", "received_true", "actual_target_true", "shadow_target_true",
)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class Recorder:
    def __init__(self, dispatch):
        self.dispatch = dispatch
        self.target = None

    def choose(self, robot, candidates, pos, t):
        self.target = self.dispatch.choose(robot, candidates, pos, t)
        return self.target


def recorded_decision(robot, observation, patch, reports, t):
    dispatch = robot.dispatch
    recorder = Recorder(dispatch)
    robot.dispatch = recorder
    try:
        view, occupied = patch
        action = robot.decide(observation, view, occupied, reports, "assigned", t)
        return recorder.target, action
    finally:
        robot.dispatch = dispatch


def addressed(codes, radio):
    out = [set() for _ in range(4)]
    for code in codes:
        if code >= 0:
            out[radio.owners[code]].add(code)
    return out


def episode(layout_name, seed, arm, geometry, source_key, path):
    """Collect or verify a complete episode, resuming only an identical source receipt."""
    if arm not in ALLOWED:
        raise ValueError(arm)
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            row = json.loads(data["row"].item())
            assert (row["layout_name"], row["seed"], row["arm"], row["source_key"]) == (
                layout_name, seed, arm, source_key)
            assert data["signal_keys"].tolist() == list(SIGNAL_KEYS)
            assert all(digest(data[k]) == row[k + "_sha256"] for k in data.files
                       if k not in ("row", "signal_keys"))
            assert row["deliveries"] == int(data["events"].sum()) == len(data["replacements"])
            return row["deliveries"]

    ns, robot_type, counts = previous.frozen_components()
    env = ns["gym"].make(
        "rware-small-4ag-v2", disable_env_checker=True, observation_type=ns["ObservationType"].DICT,
        reward_type=ns["RewardType"].GLOBAL, sensor_range=2, request_queue_size=4, max_steps=500,
        max_inactivity_steps=500, normalised_coordinates=False, msg_bits=0,
        **({"layout": geometry} if geometry is not None else {}),
    )
    try:
        obs, _ = env.reset(seed=seed)
        raw = env.unwrapped
        rendered = previous.map_text(raw)
        assert geometry is None or rendered == geometry.strip()
        layout = ns["Layout"](raw.highways.copy(), raw.goals)
        assert len(layout.racks) == 80 and len(layout.goals) == 2
        raw.request_queue = ns["ScoredQueue"](raw.request_queue)
        dispatch = ns["Dispatch"](False)
        dispatch.counts[:] = counts
        robots = [robot_type(i, layout) for i in range(4)]
        for robot in robots:
            robot.dispatch = dispatch
        radio_seed = seed + 281703
        radio = Radio(layout, radio_seed)

        def queue():
            return [s.id for s in raw.request_queue]

        initial_queue = queue()
        initial = previous.json_digest([rendered, raw.grid.tolist(), initial_queue,
                                        [int(a.dir.value) for a in raw.agents]])
        actions = np.empty((500, 4), np.uint8)
        rewards = np.empty((500, 4), np.float32)
        events = np.empty(500, np.uint8)
        signal = np.empty((len(SLOTS), 4, len(SIGNAL_KEYS)), np.int16)
        replacements = []
        for t in range(500):
            patches = [ns["read_patch"](o, layout) for o in obs]
            radio.observe(patches, t)
            if t in SLOTS:
                positions = [tuple(map(int, o["self"]["location"])) for o in obs]
                carrying = [bool(o["self"]["carrying_shelf"][0]) for o in obs]
                classes, known, clean, private, catalogs = radio.slot(positions, carrying, patches, t)
                clean_reports = addressed(clean, radio)
                reports = addressed(private if arm.startswith("private") else clean, radio)
                # Scorer only. Neither class assignment nor the receiver sees these shelf IDs.
                carried = {a.carrying_shelf.id for a in raw.agents if a.carrying_shelf is not None}
                truth = {(s.x, s.y) for s in raw.request_queue if s.id not in carried}
                for i, robot in enumerate(robots):
                    codes = reports[i] if classes[i] in ALLOWED[arm] else set()
                    peers = {radio.racks[c] for c in codes}
                    # Only known is mutable robot-local state. Dispatch counts are read-only
                    # at inference; the shadow has independent scalar monitoring counters.
                    shadow = copy(robot)
                    shadow.known = robot.known.copy()
                    shadow.dispatch = copy(dispatch)
                    masked_target, masked_action = recorded_decision(shadow, obs[i], patches[i], set(), t)
                    target, action = recorded_decision(robot, obs[i], patches[i], peers, t)
                    actions[t, i] = action
                    if not peers:
                        assert (target, action) == (masked_target, masked_action)
                    signal[SLOTS.index(t), i] = (
                        classes[i], len(known[i]), sum(radio.racks[k] in truth for k in known[i]),
                        len(clean_reports[i]), len(peers), target != masked_target, action != masked_action,
                        radio.indices.get(target, -1), radio.indices.get(masked_target, -1),
                        action, masked_action, clean[i], private[i], len(catalogs[i]) + 1,
                        sum(radio.racks[k] in truth for k in clean_reports[i]), len(peers & truth),
                        target in truth, masked_target in truth,
                    )
            else:
                for i, (view, occupied) in enumerate(patches):
                    actions[t, i] = robots[i].decide(obs[i], view, occupied, set(), "assigned", t)
            before = queue()
            raw.request_queue.replacements.clear()
            obs, reward, term, trunc, _ = env.step(tuple(map(int, actions[t])))
            changes = raw.request_queue.replacements
            assert bool(term or trunc) == (t == 499)
            for slot, old, new in changes:
                assert before[slot] == old and new not in before
                before[slot] = new
                replacements.append((t, slot, old, new))
            assert before == queue() and all(r == len(changes) for r in reward)
            events[t], rewards[t] = len(changes), reward
        arrays = dict(actions=actions, rewards=rewards, events=events, signal=signal,
                      replacements=np.asarray(replacements, np.int32).reshape(-1, 4),
                      initial_queue=np.asarray(initial_queue, np.int32),
                      final_queue=np.asarray(queue(), np.int32))
        row = dict(layout_name=layout_name, seed=seed, arm=arm, source_key=source_key,
                   layout_sha=previous.digest(rendered.encode()), initial=initial,
                   radio_seed=radio_seed, deliveries=int(events.sum()),
                   **{k + "_sha256": digest(v) for k, v in arrays.items()})
        temporary = path.with_suffix(".tmp.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(temporary, **arrays, signal_keys=np.asarray(SIGNAL_KEYS), row=json.dumps(row))
        temporary.replace(path)
        return row["deliveries"]
    finally:
        env.close()
