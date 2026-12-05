"""Replay recorded actions in stock RWARE and reconstruct orders and pre-read inputs."""
from collections import Counter, deque
import gzip
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from rware.warehouse import ObservationType, RewardType

from sim import new_map


def verify(ep, end_clock):
    env = gym.make("rware-small-4ag-v2", observation_type=ObservationType.DICT,
                   reward_type=RewardType.GLOBAL, sensor_range=2, request_queue_size=4,
                   max_inactivity_steps=500, max_steps=500, normalised_coordinates=False,
                   msg_bits=0, disable_env_checker=True,
                   **({"layout":new_map()} if ep["layout"]=="new" else {}))
    try:
        env.reset(seed=ep["seed"])
        raw = env.unwrapped
        # With recorded actions and global rewards the stock simulator handles motion
        # independently of our offered-demand ledger. Never install the study's queue adapter.
        raw.request_queue = []
        sites = [(int(x),int(y)) for y,x in zip(*np.where(~raw.highways.astype(bool)))]
        assert len(sites) == len(raw.shelfs) == 80
        jobs = {j["shelf"]:j for j in ep["jobs"]}
        for sid, job in jobs.items():
            s = raw.shelfs[sid-1]
            assert job["owner"] == sites.index((s.x,s.y)) % 4
        actions = np.frombuffer(bytes.fromhex(ep["actions"]),dtype=np.uint8).reshape((500,4))
        admissions = {(s["t"],s["i"]):s for s in ep["slots"]}
        releases = sorted(ep["jobs"],key=lambda j:j["release"])
        waiting, active, served = deque(), set(), {}
        memory = [{} for _ in range(4)]
        coins = np.random.default_rng(ep["seed"]+281703).random((5,4,2))
        gates_checked = 0
        for t,actions_t in enumerate(actions):
            assert raw._cur_steps == t
            waiting.extend(j["shelf"] for j in releases if j["release"]==t)
            while waiting and len(active)<4:
                active.add(waiting.popleft())
            positives = {(s.x,s.y) for s in raw.shelfs if s.id in active}
            poses = [(a.x,a.y) for a in raw.agents]
            for i,(x,y) in enumerate(poses):
                direct = memory[i]
                for p in list(direct):
                    if t-direct[p]>8:
                        del direct[p]
                for p in sites[i::4]:
                    if max(abs(x-p[0]),abs(y-p[1]))<=2:
                        if p in positives:
                            direct[p]=t
                        else:
                            direct.pop(p,None)
            if t%100==0:
                catalogs = []
                for sender,(x,y) in enumerate(poses):
                    opts = []
                    for k,(rx,ry) in enumerate(sites):
                        owner=k%4
                        ox,oy=poses[owner]
                        if owner!=sender and max(abs(rx-x),abs(ry-y))<=2 and max(abs(rx-ox),abs(ry-oy))>2 and abs(rx-ox)+abs(ry-oy)<=16:
                            opts.append(k)
                    opts.sort(key=lambda k:sites[k])
                    catalogs.append(opts)
                    truthful=[k for k in opts if sites[k] in positives]
                    def priority(k):
                        ox,oy=poses[k%4]
                        rx,ry=sites[k]
                        return abs(rx-ox)+abs(ry-oy),sites[k]
                    clean=min(truthful,key=priority,default=-1)
                    keep,draw=coins[t//100,sender]
                    alternatives=[k for k in [-1]+opts if k!=clean]
                    private=clean
                    if alternatives and keep>=np.exp(4)/(np.exp(4)+len(opts)):
                        private=alternatives[int(draw*len(alternatives))]
                    row=admissions[t,sender]
                    assert (row["sent_clean"],row["sent_private"],row["catalog_size"])==(clean,private,1+len(opts))
                for i,(x,y) in enumerate(poses):
                    row=admissions[t,i]
                    visible={k for c in catalogs for k in c if k%4==i}
                    live=[j for j in releases if j["owner"]==i and j["shelf"] not in served and j["release"]<=t
                          and (j["due"]>t if end_clock else j["due"]>=t)]
                    focal=min(live,key=lambda j:(j["due"],j["id"]),default=None)
                    assert (row["focal"],row["slack"])==((focal["id"],focal["due"]-t) if focal else (-1,-1))
                    assert bool(row["known"]) == bool(memory[i])
                    assert row["eligible"] == bool(visible and raw.agents[i].carrying_shelf is None)
                    assert row["capacity"] == len(visible)
                    assert row["distance"] == min((abs(x-sites[k][0])+abs(y-sites[k][1]) for k in visible),default=-1)
                    gates_checked+=1
            env.step(tuple(map(int,actions_t)))
            for shelf in raw.shelfs:
                if shelf.id in active and (shelf.x,shelf.y) in raw.goals:
                    served[shelf.id]=raw._cur_steps if end_clock else t
            active.difference_update(served)
        expected={s:j["completion"] for s,j in jobs.items() if j["completion"]>=0}
        assert served==expected
        return dict(deliveries=len(served),gate_inputs=gates_checked)
    finally:
        env.close()


def main(name):
    here=Path(__file__).resolve().parent
    study=here.parent/name
    counter=Counter()
    records=[]
    for split in ("e1","e2","e3"):
        cells=set()
        for path in sorted((study/"traces"/split).glob("*.json.gz")):
            cell=path.name.rsplit("-",1)[0]
            if cell in cells:
                continue
            evidence=json.loads(gzip.decompress(path.read_bytes()))
            for ep in evidence["arms"].values():
                counts=verify(ep,study==here)
                records.append(dict(split=split,seed=ep["seed"],arm=ep["arm"],**counts))
                counter.update(counts)
            cells.add(cell)
        assert len(cells)==(8 if split=="e3" else 2)
    out=dict(study=name,trajectories=len(records),totals=dict(counter),records=records)
    (here/("physics_"+name+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(name, len(records),"trajectories",dict(counter))


if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "deadline_rss_v2")
