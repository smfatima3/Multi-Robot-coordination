"""Paired RWARE evaluation of a decentralised scripted local-sighting policy."""
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import deque
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware
import yaml
from rware.warehouse import Action, Direction, ObservationType, RewardType

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
OFFSETS = ((0,-1),(1,0),(0,1),(-1,0))
TURN_ORDER = [Direction.UP.value, Direction.RIGHT.value, Direction.DOWN.value, Direction.LEFT.value]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manhattan(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])


class Layout:
    def __init__(self, highways, goals):
        self.height,self.width = highways.shape
        self.cells = {(x,y) for y in range(self.height) for x in range(self.width)}
        self.racks = sorted((p for p in self.cells if not highways[p[1],p[0]]),key=lambda p:(p[1],p[0]))
        self.owners = {p:index%4 for index,p in enumerate(self.racks)}
        self.roads = self.cells - set(self.racks)
        self.goals = list(goals)
        self.neighbors = {p:[(p[0]+dx,p[1]+dy) for dx,dy in OFFSETS
                             if (p[0]+dx,p[1]+dy) in self.cells] for p in self.cells}
        self.waypoints = [(1,2),(7,2),(7,7),(1,7),(1,12),(7,12),(7,17),(1,17)]
        assert (self.width,self.height)==(10,20)


def read_patch(obs,layout):
    x,y = map(int,obs["self"]["location"])
    view = {}
    agents = set()
    for i,item in enumerate(obs["sensors"]):
        dy,dx = divmod(i,5)
        pos=(x+dx-2,y+dy-2)
        if pos in layout.owners:
            view[pos] = bool(item["has_shelf"][0] and item["shelf_requested"][0])
        if item["has_agent"][0] and pos!=(x,y):
            agents.add(pos)
    return view,agents


class Robot:
    def __init__(self,index,layout):
        self.index=index
        self.layout=layout
        self.known={}
        self.waypoint=index*2
        self.home=None
        self.returning=False
        self.pick_attempt=None
        self.prev_pos=None
        self.last_action=Action.NOOP
        self.blockage=0

    def move(self,pos,heading,target,occupied,carrying,t):
        if target==pos:
            return Action.NOOP
        allowed=self.layout.roads|{pos,target} if carrying else self.layout.cells
        # Never step into a currently occupied cell. A brief sidestep breaks
        # some narrow-aisle stand-offs without requiring others' planned moves.
        if self.blockage>=2:
            choices=[p for p in self.layout.neighbors[pos] if p in allowed and p not in occupied]
            if choices:
                target=choices[(self.index+t//3)%len(choices)]
        visited={pos}
        paths=deque([(pos,None)])
        while paths:
            p,first=paths.popleft()
            if p==target:
                dx,dy=first[0]-pos[0],first[1]-pos[1]
                desired=OFFSETS.index((dx,dy))
                amount=(desired-TURN_ORDER.index(heading))%4
                return [Action.FORWARD,Action.RIGHT,Action.RIGHT,Action.LEFT][amount]
            options=self.layout.neighbors[p]
            shift=self.index%len(options)
            for nxt in options[shift:]+options[:shift]:
                if nxt in allowed and nxt not in occupied and nxt not in visited:
                    visited.add(nxt)
                    paths.append((nxt,first if first is not None else nxt))
        return Action.NOOP

    def decide(self,obs,view,occupied,peer_locations,arm,t):
        pos=tuple(map(int,obs["self"]["location"]))
        carrying=bool(obs["self"]["carrying_shelf"][0])
        heading=obs["self"]["direction"]
        if self.last_action in (Action.FORWARD,Action.NOOP) and pos==self.prev_pos:
            self.blockage+=1
        elif self.prev_pos!=pos:
            self.blockage=0
        self.known={p:seen for p,seen in self.known.items() if t-seen<=32}
        self.known.update((p,t) for p in peer_locations)
        for p,requested in view.items():
            if requested:
                self.known[p]=t
            else:
                self.known.pop(p,None)
        if carrying:
            if self.home is None:
                self.home=self.pick_attempt
                assert self.home is not None
            if pos in self.layout.goals:
                self.returning=True
            if self.returning and pos==self.home:
                action=Action.TOGGLE_LOAD
            else:
                target=self.home if self.returning else min(self.layout.goals,key=lambda p:(manhattan(pos,p),p))
                action=self.move(pos,heading,target,occupied,True,t)
        else:
            self.home=None
            self.returning=False
            candidates=[p for p in self.known if arm=="unrestricted_local" or self.layout.owners[p]==self.index]
            if candidates:
                target=min(candidates,key=lambda p:(manhattan(pos,p),p))
            else:
                if pos==self.layout.waypoints[self.waypoint] or (t>0 and t%40==0):
                    self.waypoint=(self.waypoint+1)%len(self.layout.waypoints)
                target=self.layout.waypoints[self.waypoint]
            if pos==target and target in candidates and view.get(pos,False):
                self.pick_attempt=pos
                action=Action.TOGGLE_LOAD
            else:
                action=self.move(pos,heading,target,occupied,False,t)
        self.prev_pos=pos
        self.last_action=action
        return action.value


def action_vector(robots,obs,layout,arm,t,permutation):
    patches=[read_patch(o,layout) for o in obs]
    sightings=[{p for p,req in view.items() if req} for view,_ in patches]
    actions=[]
    received=0
    for i,robot in enumerate(robots):
        peers=set().union(*(sightings[j] for j in range(len(robots)) if j!=i))
        if arm=="scrambled":
            peers={permutation[p] for p in peers}
        elif arm!="live":
            peers=set()
        view,occupied=patches[i]
        received+=len(peers-set(view))
        actions.append(robot.decide(obs[i],view,occupied,peers,arm,t))
    return actions,received,sum(len(v) for v in sightings)


def queue(env):
    # Scorer only. Dynamic simulator internals never enter Robot.decide.
    return [s.id for s in env.unwrapped.request_queue]


def run(seed,arm,envcfg):
    kwargs={k:envcfg[k] for k in ("sensor_range","request_queue_size","max_steps","max_inactivity_steps",
                                   "normalised_coordinates","msg_bits")}
    env=gym.make(envcfg["id"],disable_env_checker=True,observation_type=ObservationType.DICT,
                 reward_type=RewardType.GLOBAL,**kwargs)
    obs,_=env.reset(seed=seed)
    raw=env.unwrapped
    layout=Layout(raw.highways.copy(),raw.goals)
    roster=[Robot(i,layout) for i in range(4)]
    rng=np.random.default_rng(seed+7000000)
    while True:
        perm=rng.permutation(len(layout.racks))
        if all(a!=b for a,b in enumerate(perm)): break
    permutation=dict(zip(layout.racks,[layout.racks[i] for i in perm],strict=True))
    initial=sha(json.dumps([raw.grid.tolist(),queue(env),[int(a.dir.value) for a in raw.agents]]).encode())
    steps=envcfg["max_steps"]
    actions=np.zeros((steps,4),np.uint8)
    events=np.zeros(steps,np.uint8)
    rx=np.zeros(steps,np.int16)
    reports=np.zeros(steps,np.int16)
    for t in range(steps):
        actions[t],rx[t],reports[t]=action_vector(roster,obs,layout,arm,t,permutation)
        prev=queue(env)
        obs,reward,term,trunc,_=env.step(tuple(map(int,actions[t])))
        changed=sum(a!=b for a,b in zip(prev,queue(env),strict=True))
        assert all(float(r)==changed for r in reward)
        assert bool(term or trunc)==(t+1==steps)
        events[t]=changed
    env.close()
    result=dict(seed=seed,arm=arm,initial_sha256=initial,steps=steps,deliveries=int(events.sum()),
                throughput=float(events.sum()/steps),positive=int(events.any()),reports_generated=int(reports.sum()),
                outside_view_reports_received=int(rx.sum()),actions_sha256=sha(actions.tobytes()))
    return result,actions,events,rx,reports


def summary(rows):
    spec=PROTOCOL["episode_seeds"]
    seeds=list(range(spec["first"],spec["first"]+spec["count"]))
    arm_ids=PROTOCOL["arms"]
    cells={(r["seed"],r["arm"]):r for r in rows}
    assert len(cells)==len(rows)==len(seeds)*len(arm_ids)
    assert all(len({cells[s,a]["initial_sha256"] for a in arm_ids})==1 for s in seeds)
    vals={a:np.array([cells[s,a]["deliveries"] for s in seeds]) for a in arm_ids}
    idx=np.random.default_rng(PROTOCOL["bootstrap"]["seed"]).integers(len(seeds),size=(20000,len(seeds)))
    effects={}
    for a in arm_ids[1:]:
        d=vals["live"]-vals[a]
        effects[a]=dict(paired_mean=float(d.mean()),bootstrap_95=np.quantile(d[idx].mean(axis=1),[.025,.975]).tolist(),
                        wins=int(sum(d>0)),ties=int(sum(d==0)),losses=int(sum(d<0)),seed_differences=d.tolist())
    return dict(episodes_per_arm=len(seeds),arms={a:dict(total=int(d.sum()),mean=float(d.mean()),positive_episodes=int(sum(d>0)))
                                                for a,d in vals.items()},live_minus=effects)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    envcfg=yaml.safe_load(args.config.read_text())["environment"]
    assert envcfg["id"]=="rware-small-4ag-v2" and envcfg["sensor_range"]==2 and envcfg["max_steps"]==500
    assert envcfg["msg_bits"]==0 and envcfg["reward_type"]=="global" and version("rware")=="2.0.0"
    manifest=dict(code_sha256=sha(Path(__file__).read_bytes()),protocol_sha256=sha((HERE/"protocol.json").read_bytes()),
                  config_sha256=sha(args.config.read_bytes()),environment=envcfg,python=platform.python_version(),
                  versions={p:version(p) for p in ("rware","gymnasium","numpy","networkx","PyYAML")})
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    t0=time.perf_counter()
    allrows=[]
    spec=PROTOCOL["episode_seeds"]
    with (args.output/"episodes.csv").open("w",newline="") as handle:
        writer=None
        for seed in range(spec["first"],spec["first"]+spec["count"]):
            outcomes={}
            for arm in PROTOCOL["arms"]:
                row,act,ev,rx,msg=run(seed,arm,envcfg)
                for k,data in (("actions",act),("deliveries",ev),("out_of_view",rx),("sent",msg)):
                    outcomes[arm+"_"+k]=data
                allrows.append(row)
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
            np.savez_compressed(args.output/f"trace_{seed}.npz",**outcomes)
            if (seed-spec["first"]+1)%8==0:
                print(seed,"completed all four arms",flush=True)
    s=summary(allrows)
    s["seconds"]=time.perf_counter()-t0
    (args.output/"summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s["arms"]),flush=True)


if __name__=="__main__":
    main()
