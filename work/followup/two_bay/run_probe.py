import csv
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware
from rware.warehouse import Direction, Action, RewardType, ObservationType


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_text())


@dataclass(frozen=True)
class Scenario:
    distance: int
    scout_side: int
    heading: str
    request: int
    fallback: int
    independent: int

    @property
    def bays(self):
        return ((1,2),(1+2*self.distance,2))

    @property
    def start(self):
        return (1+self.distance,2)


def warehouse(scenario):
    width = 3 + 2*scenario.distance
    aisle = list("."*width)
    for x,_ in scenario.bays:
        aisle[x]="X"
    aisle[scenario.start[0]]="g"
    layout="\n".join(["."*width]*2+["".join(aisle)]+["."*width]*2)
    horizon = 4*scenario.distance+12
    env = gym.make("rware-small-2ag-v2", layout=layout, sensor_range=2,
                   request_queue_size=1, msg_bits=0, max_steps=horizon, max_inactivity_steps=horizon,
                   observation_type=ObservationType.DICT, reward_type=RewardType.GLOBAL,
                   normalised_coordinates=False, disable_env_checker=True)
    env.reset(seed=820000 + scenario.distance*100 + scenario.scout_side*10 + int(scenario.heading=="DOWN"))
    raw=env.unwrapped
    courier,scout=raw.agents
    courier.x,courier.y=scenario.start
    courier.dir=Direction[scenario.heading]
    scout.x,scout.y=scenario.bays[scenario.scout_side][0],1
    scout.dir=Direction.DOWN
    raw.request_queue=[next(s for s in raw.shelfs if (s.x,s.y)==scenario.bays[scenario.request])]
    raw._recalc_grid()
    return env,tuple(raw._make_obs(a) for a in raw.agents)


def native_hash(o):
    data=json.dumps(o,sort_keys=True,default=lambda v:v.tolist(),separators=(",",":"))
    return hashlib.sha256(data.encode()).hexdigest()


def sensed_request(obs,bays):
    """Infer order from a locally visible shelf, using the public one-of-two constraint."""
    x,y=map(int,obs["self"]["location"])
    information=set()
    for i,(bx,by) in enumerate(bays):
        dx,dy=bx-x,by-y
        if abs(dx)<=2 and abs(dy)<=2:
            cell=obs["sensors"][(dy+2)*5+dx+2]
            if cell["has_shelf"][0]:
                information.add(i if cell["shelf_requested"][0] else 1-i)
    if len(information)>1:
        raise ValueError("Inconsistent local order observations")
    return next(iter(information),None)


def drive(obs,target_x):
    x=int(obs["self"]["location"][0])
    if x==target_x:
        return Action.TOGGLE_LOAD
    desired=Direction.LEFT if target_x<x else Direction.RIGHT
    facing=Direction(int(obs["self"]["direction"]))
    around=[Direction.UP,Direction.RIGHT,Direction.DOWN,Direction.LEFT]
    turns=(around.index(desired)-around.index(facing)) % 4
    return (Action.FORWARD,Action.RIGHT,Action.RIGHT,Action.LEFT)[turns]


def run(s,observation,channel):
    env,obs=warehouse(s)
    try:
        raw=env.unwrapped
        hidden=sensed_request(obs[0],s.bays)
        assert hidden is None
        fingerprint=native_hash(obs[0])
        honest=sensed_request(obs[1],s.bays)
        assert honest == s.request
        bit={"live":honest,"masked":None,"independent":s.independent}[channel]
        # Only the redundant-information arm exposes the assigned order directly.
        board=s.request if observation=="order_board" else None
        target=board if board is not None else (bit if bit is not None else s.fallback)
        first_target=target
        horizon=4*s.distance+12
        cutoff=2*s.distance+5
        actions=[]
        first_sight=None
        delivered=False
        for step in range(1,horizon+1):
            before=raw.request_queue[0].id
            carrying=bool(obs[0]["self"]["carrying_shelf"][0])
            if not carrying:
                direct=sensed_request(obs[0],s.bays)
                if direct is not None:
                    if first_sight is None:
                        first_sight=step-1
                    target=direct
            action=drive(obs[0],s.start[0] if carrying else s.bays[target][0])
            actions.append(action.value)
            obs,reward,done,trunc,_=env.step((action.value,Action.NOOP.value))
            delivered=before != raw.request_queue[0].id
            assert list(reward)==[float(delivered)]*2
            if delivered or done or trunc:
                break
        return dict(**vars(s),visibility=observation,channel=channel,receiver_obs_sha256=fingerprint,
                    sender_bit=honest,delivered_bit=bit,board_bit=board,first_target=first_target,
                    correct_first_target=int(first_target==s.request),first_action=actions[0],
                    first_local_confirmation=first_sight,delivery_time=step if delivered else None,
                    restricted_time=step,deadline=cutoff,on_time=int(delivered and step<=cutoff),
                    delivered=int(delivered),actions=" ".join(map(str,actions)))
    finally:
        env.close()


def main():
    fields=["distances_from_center","scout_sides","courier_orientations","requested_sides",
            "masked_fallback_sides","independent_message_sides"]
    scenarios = [Scenario(*v) for v in itertools.product(*(SPEC[k] for k in fields))]
    rows = [run(s,o,c) for s in scenarios for o in SPEC["observability"] for c in SPEC["channels"]]
    assert len(rows)==576
    twins={}
    for r in rows:
        twins.setdefault((r["distance"],r["scout_side"],r["heading"]),set()).add(r["receiver_obs_sha256"])
    assert len(twins)==12 and all(len(h)==1 for h in twins.values())
    by_arm={}
    for o,c in itertools.product(SPEC["observability"],SPEC["channels"]):
        arm=[r for r in rows if r["visibility"]==o and r["channel"]==c]
        by_arm[o+"_"+c]={k:float(np.mean([r[k] for r in arm])) for k in
                          ("correct_first_target","restricted_time","on_time","delivered")}
        by_arm[o+"_"+c]["n_design_cells"]=len(arm)
        by_arm[o+"_"+c]["censored"]=sum(1-r["delivered"] for r in arm)
    outcomes={}
    for o in SPEC["observability"]:
        for c in ("masked","independent"):
            t=by_arm[o+"_"+c]["restricted_time"]-by_arm[o+"_live"]["restricted_time"]
            differences=[]
            for i in range(0,len(rows),6):
                matched=rows[i:i+6]
                live=next(r for r in matched if r["visibility"]==o and r["channel"]=="live")
                alt=next(r for r in matched if r["visibility"]==o and r["channel"]==c)
                differences.append(int(live["first_action"]!=alt["first_action"]))
            outcomes[o+"_"+c]={"excess_steps":t,"first_action_changes":sum(differences)}
    summary={"arms":by_arm,"paired":outcomes,"hidden_minus_visible_extra_steps":
             outcomes["hidden_masked"]["excess_steps"]-outcomes["order_board_masked"]["excess_steps"],
             "geometry_heading_scout_blocks":len(twins),"protocol_sha256":hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()}
    with (HERE/"episodes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (HERE/"results.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
