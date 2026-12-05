"""One-shot shelf dispatch in a four-rack RWARE fixture. Run from the frozen notebook."""
import argparse
import csv
import hashlib
import json
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware
from rware.warehouse import Action, Direction, ObservationType, RewardType
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
CONDITIONS = ("local80", "peer_only", "local_exact")
CHANNELS = ("private", "masked", "clean", "unrelated")
CENTER = (13,13)
VECTORS = ((0,-1),(1,0),(0,1),(-1,0))
COMPASS = (Direction.UP,Direction.RIGHT,Direction.DOWN,Direction.LEFT)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def freeze_hash():
    return digest((HERE/"experiment.py").read_bytes()+(HERE/"protocol.json").read_bytes())


def random_inputs(seed):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    truth = int(streams[0].integers(4))
    radii = streams[1].permutation([8,9,10,11]).tolist()
    heading = int(streams[1].integers(4))
    cue = truth if streams[2].random()<.8 else int(streams[2].choice([r for r in range(4) if r!=truth]))
    ranks = streams[3].permutation(4).tolist()
    flips = (streams[4].random(3)>=.8).astype(int).tolist()
    donor = int(streams[5].integers(4))
    return dict(seed=seed,truth=truth,radii=radii,heading=heading,cue=cue,ranks=ranks,flips=flips,donor=donor)


def request_bits(truth):
    return tuple(int(k==truth) for k in range(3))


def decode(symbols,condition,cue,channel,ranks):
    # Integer likelihood ratios avoid floating-point differences on exact MAP ties.
    prior = [1]*4
    if condition == "local80":
        prior = [12 if k==cue else 1 for k in range(4)]
    if condition == "local_exact":
        prior = [int(k==cue) for k in range(4)]
    scores = []
    for k,weight in enumerate(prior):
        if channel == "masked":
            likelihood = 1
        elif channel == "clean":
            likelihood = int(request_bits(k)==tuple(symbols))
        else:
            agreements = sum(int(a==b) for a,b in zip(symbols,request_bits(k),strict=True))
            likelihood = 4**agreements
        scores.append(weight*likelihood)
    assert max(scores)>0
    return max(ranks,key=lambda k:scores[k])


def create(s):
    bays = [(CENTER[0]+dx*d,CENTER[1]+dy*d) for (dx,dy),d in zip(VECTORS,s["radii"],strict=True)]
    grid = [["."]*27 for _ in range(27)]
    for x,y in bays:
        grid[y][x]="X"
    grid[CENTER[1]][CENTER[0]]="g"
    layout = "\n".join("".join(row) for row in grid)
    env = gym.make("rware-small-4ag-v2",layout=layout,sensor_range=2,request_queue_size=1,
                   msg_bits=0,max_steps=110,max_inactivity_steps=110,observation_type=ObservationType.DICT,
                   reward_type=RewardType.GLOBAL,normalised_coordinates=False,disable_env_checker=True)
    env.reset(seed=s["seed"])
    raw=env.unwrapped
    for a,pos in zip(raw.agents,[CENTER]+[(x+1,y+1) for x,y in bays[:3]],strict=True):
        a.x,a.y=pos
        a.dir=Direction(s["heading"]) if a is raw.agents[0] else Direction.UP
    raw.request_queue=[next(sh for sh in raw.shelfs if (sh.x,sh.y)==bays[s["truth"]])]
    raw._recalc_grid()
    obs=tuple(raw._make_obs(a) for a in raw.agents)
    fingerprint=digest(json.dumps([layout,raw.grid.tolist(),raw.request_queue[0].id,
                                   [a.dir.value for a in raw.agents]],separators=(",",":")).encode())
    return env,obs,bays,fingerprint


def sightings(obs,bays):
    x,y=map(int,obs["self"]["location"])
    seen={}
    for k,(bx,by) in enumerate(bays):
        dx,dy=bx-x,by-y
        if abs(dx)<=2 and abs(dy)<=2:
            cell=obs["sensors"][(dy+2)*5+dx+2]
            if cell["has_shelf"][0]:
                seen[k]=int(cell["shelf_requested"][0])
    return seen


def move(obs,dest):
    x,y=map(int,obs["self"]["location"])
    if (x,y)==dest:
        return Action.TOGGLE_LOAD
    tx,ty=dest
    if x!=tx and y!=ty:
        tx,ty=CENTER
    aim = Direction.RIGHT if tx>x else Direction.LEFT if tx<x else Direction.DOWN if ty>y else Direction.UP
    facing = Direction(int(obs["self"]["direction"]))
    return (Action.FORWARD,Action.RIGHT,Action.RIGHT,Action.LEFT)[(COMPASS.index(aim)-COMPASS.index(facing))%4]


def drive(s,first):
    env,obs,bays,initial=create(s)
    try:
        raw=env.unwrapped
        assert sightings(obs[0],bays)=={}
        flags=[sightings(obs[i+1],bays) for i in range(3)]
        assert all(set(f)=={i} for i,f in enumerate(flags))
        bits=[f[i] for i,f in enumerate(flags)]
        assert tuple(bits)==request_bits(s["truth"])
        target=first
        ruled_out=set()
        actions=[]
        corrections=[]
        first_motion=None
        for step in range(1,111):
            o=obs[0]
            x,y=map(int,o["self"]["location"])
            carrying=bool(o["self"]["carrying_shelf"][0])
            old=target
            if not carrying:
                seen=sightings(o,bays)
                ruled_out.update(k for k,flag in seen.items() if not flag)
                positive=[k for k,flag in seen.items() if flag]
                if positive:
                    target=positive[0]
                elif target in ruled_out:
                    target=min((k for k in s["ranks"] if k not in ruled_out),
                               key=lambda k:abs(x-bays[k][0])+abs(y-bays[k][1]))
            if old!=target:
                corrections.append([step,old,target])
            action=move(o,CENTER if carrying else bays[target])
            if first_motion is None and action==Action.FORWARD:
                first_motion=int(o["self"]["direction"])
            actions.append(action.value)
            before=raw.request_queue[0].id
            obs,reward,done,trunc,_=env.step((action.value,)+(Action.NOOP.value,)*3)
            after=raw.request_queue[0].id
            event=int(after!=before)
            assert list(reward)==[float(event)]*4
            if event or done or trunc:
                return dict(first=first,initial=initial,scout_bits=bits,actions=actions,
                            first_motion=first_motion,corrections=corrections,steps=step,
                            event=event,queue_event=[step,before,after,list(reward)] if event else None)
        raise AssertionError("Simulator did not terminate by step 110")
    finally:
        env.close()


def evaluate(seed):
    s=random_inputs(seed)
    routes=[drive(s,k) for k in range(4)]
    assert len({v["initial"] for v in routes})==1
    bits=routes[0]["scout_bits"]
    assert all(v["scout_bits"]==bits for v in routes)
    private=[a^b for a,b in zip(bits,s["flips"],strict=True)]
    unrelated=[a^b for a,b in zip(request_bits(s["donor"]),s["flips"],strict=True)]
    frames=[]
    for condition in CONDITIONS:
        cue=s["truth"] if condition=="local_exact" else s["cue"]
        for channel in CHANNELS:
            sent = bits if channel=="clean" else unrelated if channel=="unrelated" else private
            delivered = None if channel=="masked" else sent
            first=decode(delivered,condition,cue,channel,s["ranks"])
            route=routes[first]
            frames.append(dict(condition=condition,channel=channel,transmitted=sent,received=delivered,
                               first=first,first_motion=route["first_motion"],correct=int(first==s["truth"]),
                               on_time=int(route["event"] and route["steps"]<=34),event=route["event"],steps=route["steps"]))
    return dict(scenario=s,routes=routes,frames=frames)


def exact_interval(count,n,alpha):
    return (0.0 if count==0 else float(beta.ppf(alpha/2,count,n-count+1)),
            1.0 if count==n else float(beta.ppf(1-alpha/2,count+1,n-count)))


def paired(left,right,primary):
    d=left-right
    n=len(d)
    wins,losses=int((d==1).sum()),int((d==-1).sum())
    alpha=.05/(4 if primary else 2)
    w=exact_interval(wins,n,alpha)
    l=exact_interval(losses,n,alpha)
    return dict(mean=float(d.mean()),ci=[w[0]-l[1],w[1]-l[0]],wins=wins,losses=losses,ties=n-wins-losses)


def summarize(records):
    rows=[{(f["condition"],f["channel"]):f for f in r["frames"]} for r in records]
    def arr(c,a,key):
        return np.array([r[c,a][key] for r in rows],dtype=int)
    arms={}
    comparisons={}
    for c in CONDITIONS:
        base=arr(c,"masked","on_time")
        for a in CHANNELS:
            current=arr(c,a,"on_time")
            acts=arr(c,a,"first")
            old=arr(c,"masked","first")
            changed=acts!=old
            gains=current-base
            assert np.all(gains[~changed]==0)
            arms[f"{c}/{a}"]=dict(on_time=int(current.sum()),eventual=int(arr(c,a,"event").sum()),
                                   first_correct=int(arr(c,a,"correct").sum()),mean_censored_steps=float(arr(c,a,"steps").mean()))
            if a=="masked":
                continue
            ans=paired(current,base,a=="private" and c in ("local80","peer_only"))
            correct=arr(c,a,"correct")!=0
            formerly_correct=arr(c,"masked","correct")!=0
            ans.update(changed_target=int(changed.sum()),changed_first_motion=int((arr(c,a,"first_motion")!=arr(c,"masked","first_motion")).sum()),
                       corrected_target=int((correct & ~formerly_correct).sum()),spoiled_target=int((~correct & formerly_correct).sum()),
                       on_time_wins_with_target_change=int(((gains==1)&changed).sum()),on_time_losses_with_target_change=int(((gains==-1)&changed).sum()))
            comparisons[f"{c}/{a}-masked"]=ans
    lo,hi=comparisons["local80/private-masked"]["ci"]
    margin=PROTOCOL["effect_margin"]
    equiv=-margin<lo and hi<margin
    benefit=comparisons["peer_only/private-masked"]["ci"][0]>margin
    return dict(n=len(rows),simulated_trajectories=4*len(rows),arms=arms,comparisons=comparisons,
                local_equivalence=equiv,peer_only_benefit=benefit,both_pass=equiv and benefit)


def run(mode,out):
    assert __debug__
    out=Path(out)/mode
    out.mkdir(parents=True,exist_ok=True)
    spec=PROTOCOL["sample"]
    seeds=spec["smoke_seeds"] if mode=="smoke" else list(range(spec["first_seed"],spec["first_seed"]+spec["count"]))
    lock=dict(mode=mode,source=freeze_hash(),seeds=seeds,versions={k:version(k) for k in ("gymnasium","rware","numpy","scipy")},
              python=platform.python_version())
    marker=out/"lock.json"
    if marker.exists():
        assert json.loads(marker.read_bytes())==lock
    else:
        marker.write_text(json.dumps(lock,indent=2))
    cases=out/"cases"
    cases.mkdir(exist_ok=True)
    records=[]
    for i,s in enumerate(seeds,1):
        p=cases/f"{s}.json"
        if p.exists():
            data=json.loads(p.read_bytes())
            assert data["scenario"]==random_inputs(s)
        else:
            data=evaluate(s)
            tmp=p.with_suffix(".partial")
            tmp.write_text(json.dumps(data,separators=(",",":")))
            tmp.replace(p)
        records.append(data)
        if i%64==0:
            print(f"{i}/{len(seeds)} paired starts complete",flush=True)
    result=summarize(records)
    result["mode"]=mode
    (out/"results.json").write_text(json.dumps(result,indent=2))
    with (out/"decisions.csv").open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=["seed","truth","condition","channel","first","first_motion","correct","on_time","event","steps"])
        writer.writeheader()
        for record in records:
            for f in record["frames"]:
                writer.writerow({k:record["scenario"].get(k,f.get(k)) for k in writer.fieldnames})
    archive=out.parent/f"RSS_dispatch_{mode}_evidence.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for p in [HERE/"experiment.py",HERE/"protocol.json",marker,out/"results.json",out/"decisions.csv",*sorted(cases.glob("*.json"))]:
            name="cases/"+p.name if p.parent==cases else p.name
            content=p.read_bytes()
            z.writestr(name,content)
            manifest[name]=digest(content)
        z.writestr("manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and all(digest(z.read(k))==v for k,v in manifest.items())
    if mode=="smoke":
        print(f"Integration check passed on {len(seeds)} disjoint starts. No held-out seeds evaluated.")
    else:
        for k in ("local80/private-masked","peer_only/private-masked"):
            print(k,result["comparisons"][k])
        print("Both predeclared criteria passed:",result["both_pass"])
    print("Evidence:",archive)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["smoke","heldout"],required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.mode,args.out)
