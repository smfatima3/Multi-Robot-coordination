"""Independent arithmetic and native-action replay for the follow-up studies."""
import csv
import json
from pathlib import Path
import sys
from collections import defaultdict

import gymnasium as gym
import numpy as np
import rware
from rware.warehouse import ObservationType, RewardType


BASE=Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


def check_bays():
    rows=read_rows(BASE/"two_bay/episodes.csv")
    keys=("distance","scout_side","heading","request","fallback","independent")
    matches=defaultdict(dict)
    obs=defaultdict(set)
    for r in rows:
        key=tuple(r[k] for k in keys)
        action=r["actions"].split()
        assert len(action)==int(r["restricted_time"])==int(r["delivery_time"])
        assert int(action[0])==int(r["first_action"])
        assert int(r["on_time"]) == int(len(action)<=int(r["deadline"]))
        assert int(r["correct_first_target"])==int(r["first_target"]==r["request"])
        matches[key][r["visibility"],r["channel"]]=r
        obs[key[:3]].add(r["receiver_obs_sha256"])
    assert all(len(s)==1 for s in obs.values()) and len(obs)==12
    assert len(matches)==96 and len(rows)==576 and all(len(m)==6 for m in matches.values())
    results={}
    for d in (4,6,8):
        diff={v:[] for v in ("hidden","order_board")}
        for key,m in matches.items():
            if int(key[0])!=d:
                continue
            for v in diff:
                diff[v].append(int(m[v,"masked"]["restricted_time"])-int(m[v,"live"]["restricted_time"]))
        results[d]={v:float(np.mean(a)) for v,a in diff.items()}
    return {"unique_geometry_heading_scout_blocks":12,"complete_factorial_cells":len(matches),
            "closed_loop_episodes":len(rows),"extra_steps_by_distance":results}


def check_native():
    root=BASE/"native/results"
    if not (root/"summary.json").is_file():
        raise FileNotFoundError("Native study is not complete")
    rows=read_rows(root/"episodes.csv")
    s=json.loads((root/"summary.json").read_text())
    spec=json.loads((BASE/"native/protocol.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=manifest["environment"]
    first=spec["episode_seeds"]["first"]
    seeds=list(range(first,first+spec["episode_seeds"]["count"]))
    arms=spec["arms"]
    data={(int(r["seed"]),r["arm"]):r for r in rows}
    assert len(data)==len(rows)==128 and set(data)=={(i,a) for i in seeds for a in arms}
    totals={a:0 for a in arms}
    replay_count=0
    checks=[seeds[0],seeds[len(seeds)//2],seeds[-1]]
    for seed in seeds:
        assert len({data[seed,a]["initial_sha256"] for a in arms})==1
        with np.load(root/f"trace_{seed}.npz",allow_pickle=False) as z:
            for arm in arms:
                actions=z[arm+"_actions"]
                events=z[arm+"_deliveries"]
                assert actions.shape==(500,4) and events.shape==(500,)
                d=int(events.sum())
                assert d==int(data[seed,arm]["deliveries"])
                totals[arm]+=d
                if seed not in checks:
                    continue
                kwargs={k:cfg[k] for k in ("sensor_range","request_queue_size","msg_bits","max_steps","max_inactivity_steps","normalised_coordinates")}
                env=gym.make(cfg["id"],reward_type=RewardType.GLOBAL,observation_type=ObservationType.DICT,
                             disable_env_checker=True,**kwargs)
                try:
                    env.reset(seed=seed)
                    for t,move in enumerate(actions):
                        q=[r.id for r in env.unwrapped.request_queue]
                        _,rew,done,trunc,_=env.step(tuple(int(x) for x in move))
                        after=[r.id for r in env.unwrapped.request_queue]
                        got=sum(a!=b for a,b in zip(q,after,strict=True))
                        assert int(events[t])==got and list(rew)==[float(got)]*4
                        assert bool(done or trunc)==(t==499)
                finally:
                    env.close()
                replay_count+=1
    assert totals=={a:s["arms"][a]["total"] for a in arms}
    differences=[int(data[i,"live"]["deliveries"])-int(data[i,"masked"]["deliveries"]) for i in seeds]
    assert differences==s["live_minus"]["masked"]["seed_differences"]
    return {"all_trace_episodes_checked":len(rows),"native_episode_trajectories_replayed":replay_count,
            "native_steps_replayed":500*replay_count,"per_arm_totals":totals,"primary_difference":float(np.mean(differences))}


if __name__=="__main__":
    output={"two_bay":check_bays(),"native":check_native()}
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/"verification.json"
    dest.write_text(json.dumps(output,indent=2))
    print(json.dumps(output))
