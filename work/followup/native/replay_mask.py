"""Supplementary same-state radio ablation on saved live trajectories."""
import argparse
import copy
import csv
import json
from pathlib import Path

from run_native import (HERE, PROTOCOL, Layout, Robot, action_vector, gym, np,
                        ObservationType, RewardType, queue, sha)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    results=args.results
    manifest=json.loads((results/"manifest.json").read_text())
    assert sha((HERE/"run_native.py").read_bytes())==manifest["code_sha256"]
    cfg=manifest["environment"]
    spec=PROTOCOL["episode_seeds"]
    rows=[]
    for seed in range(spec["first"],spec["first"]+spec["count"]):
        with np.load(results/f"trace_{seed}.npz") as archive:
            actions=archive["live_actions"]
            events=archive["live_deliveries"]
        kwargs={k:cfg[k] for k in ("sensor_range","request_queue_size","max_steps","max_inactivity_steps",
                                    "normalised_coordinates","msg_bits")}
        env=gym.make(cfg["id"],disable_env_checker=True,observation_type=ObservationType.DICT,
                     reward_type=RewardType.GLOBAL,**kwargs)
        obs,_=env.reset(seed=seed)
        layout=Layout(env.unwrapped.highways.copy(),env.unwrapped.goals)
        robots=[Robot(i,layout) for i in range(4)]
        changes=0
        team_changes=0
        for t,stored in enumerate(actions):
            # Each copy shares immutable layout and frozen predecision history;
            # decide() creates a separate memory dict before it consumes a packet.
            shadow=[copy.copy(r) for r in robots]
            masked,_,_=action_vector(shadow,obs,layout,"masked",t,{})
            live,_,_=action_vector(robots,obs,layout,"live",t,{})
            assert np.array_equal(stored,live)
            n=sum(m!=a for m,a in zip(masked,live,strict=True))
            changes+=n
            team_changes+=n>0
            old=queue(env)
            obs,reward,term,trunc,_=env.step(tuple(live))
            assert events[t]==sum(a!=b for a,b in zip(old,queue(env),strict=True))
            assert all(float(r)==float(events[t]) for r in reward) and (term or trunc)==(t==len(actions)-1)
        env.close()
        rows.append(dict(seed=seed,decisions=len(actions)*4,changed=changes,steps=len(actions),team_changed=team_changes))
    with (results/"immediate_mask_replay.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print({k:sum(r[k] for r in rows) for k in ("decisions","changed","steps","team_changed")})


if __name__=="__main__":
    main()
