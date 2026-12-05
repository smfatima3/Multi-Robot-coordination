"""Replay private_need and mute one receiver at one public release."""
from copy import copy
from pathlib import Path
import sys

import numpy as np


TRANSFER = Path(__file__).resolve().parents[1] / "continuous_transfer"
sys.path.insert(0, str(TRANSFER))
from episode import addressed, previous, recorded_decision
from radio import Radio, SLOTS


def check_original(result, path):
    with np.load(path, allow_pickle=False) as old:
        for key in ("actions", "events", "replacements", "initial_queue", "final_queue"):
            np.testing.assert_array_equal(result[key], old[key], err_msg=key)
        names = old["signal_keys"].tolist()
        signal = old["signal"]
        for dest, name in (("selected", "actual_target"), ("shadow_selected", "shadow_target"),
                           ("shadow_actions", "shadow_action")):
            np.testing.assert_array_equal(result[dest], signal[:, :, names.index(name)], err_msg=name)
        for dest, name in (("requested_ids", "actual_target_true"), ("shadow_requested_ids", "shadow_target_true")):
            np.testing.assert_array_equal(result[dest] >= 0, signal[:, :, names.index(name)], err_msg=name)


def replay(layout, seed, omit_t=-1, omit_robot=-1, expected=None):
    """Return a fresh native trajectory. expected can be a factual archive path."""
    if layout not in ("original", "side"):
        raise ValueError(layout)
    if (omit_t, omit_robot) != (-1, -1) and not (omit_t in SLOTS and omit_robot in range(4)):
        raise ValueError("Omission must specify one valid release time and receiver")
    if expected is not None and omit_t != -1:
        raise ValueError("expected checks the full factual trajectory")
    ns, robot_type, counts = previous.frozen_components()
    kwargs = {"layout": (TRANSFER / "side_layout.txt").read_text("ascii").strip()} if layout == "side" else {}
    env = ns["gym"].make(
        "rware-small-4ag-v2", disable_env_checker=True, observation_type=ns["ObservationType"].DICT,
        reward_type=ns["RewardType"].GLOBAL, sensor_range=2, request_queue_size=4, max_steps=500,
        max_inactivity_steps=500, normalised_coordinates=False, msg_bits=0, **kwargs,
    )
    try:
        obs, _ = env.reset(seed=int(seed))
        raw = env.unwrapped
        geometry = ns["Layout"](raw.highways.copy(), raw.goals)
        radio = Radio(geometry, int(seed) + 281703)
        dispatch = ns["Dispatch"](False)
        dispatch.counts[:] = counts
        robots = [robot_type(i, geometry) for i in range(4)]
        for robot in robots:
            robot.dispatch = dispatch
        raw.request_queue = ns["ScoredQueue"](raw.request_queue)
        initial = [s.id for s in raw.request_queue]
        queue = initial.copy()
        result = {k: np.full((5, 4), -1, dtype=np.int16) for k in
                  ("selected", "requested_ids", "target_dist", "shadow_selected", "shadow_requested_ids", "shadow_actions")}
        actions = np.empty((500, 4), np.uint8)
        events = np.empty(500, np.uint8)
        pickups, replacements = [], []
        loads = [-1] * 4
        for t in range(500):
            patches = [ns["read_patch"](o, geometry) for o in obs]
            radio.observe(patches, t)
            if t in SLOTS:
                k = SLOTS.index(t)
                positions = [tuple(map(int, o["self"]["location"])) for o in obs]
                carrying = [bool(o["self"]["carrying_shelf"][0]) for o in obs]
                assert carrying == [sid >= 0 for sid in loads]
                classes, _, _, private, _ = radio.slot(positions, carrying, patches, t)
                reports = addressed(private, radio)
                # This scorer is isolated from the controller and the channel.
                requested = {(s.x, s.y): s.id for s in raw.request_queue if s.id not in loads}
                for i, robot in enumerate(robots):
                    coords = {radio.racks[c] for c in reports[i]} if classes[i] == 2 else set()
                    if (t, i) == (omit_t, omit_robot):
                        coords = set()
                    shadow = copy(robot)
                    shadow.known = robot.known.copy()
                    shadow.dispatch = copy(dispatch)
                    target0, act0 = recorded_decision(shadow, obs[i], patches[i], set(), t)
                    target, act = recorded_decision(robot, obs[i], patches[i], coords, t)
                    if not coords:
                        assert (target, act) == (target0, act0)
                    actions[t, i] = act
                    result["selected"][k, i] = radio.indices.get(target, -1)
                    result["shadow_selected"][k, i] = radio.indices.get(target0, -1)
                    result["requested_ids"][k, i] = requested.get(target, -1)
                    result["shadow_requested_ids"][k, i] = requested.get(target0, -1)
                    result["shadow_actions"][k, i] = act0
                    if target is not None:
                        x, y = positions[i]
                        result["target_dist"][k, i] = abs(x - target[0]) + abs(y - target[1])
            else:
                for i, (view, occupied) in enumerate(patches):
                    actions[t, i] = robots[i].decide(obs[i], view, occupied, set(), "assigned", t)
            raw.request_queue.replacements.clear()
            obs, rewards, term, trunc, _ = env.step(tuple(map(int, actions[t])))
            assert bool(term or trunc) == (t == 499)
            for slot, old, new in raw.request_queue.replacements:
                assert queue[slot] == old and new not in queue
                queue[slot] = new
                replacements.append((t, slot, old, new))
            events[t] = len(raw.request_queue.replacements)
            assert all(r == events[t] for r in rewards) and queue == [s.id for s in raw.request_queue]
            for i, agent in enumerate(raw.agents):
                sid = agent.carrying_shelf.id if agent.carrying_shelf is not None else -1
                if sid >= 0 and loads[i] != sid:
                    assert loads[i] == -1
                    pickups.append((t, i, sid))
                loads[i] = sid
        result.update(actions=actions, events=events,
                      replacements=np.asarray(replacements, np.int32).reshape(-1, 4),
                      pickups=np.asarray(pickups, np.int32).reshape(-1, 3),
                      initial_queue=np.asarray(initial, np.int32), final_queue=np.asarray(queue, np.int32))
        if expected is not None:
            check_original(result, expected)
        return result
    finally:
        env.close()
