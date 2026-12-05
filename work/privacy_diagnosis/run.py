"""Develop release schedules on the original geometry, freeze them, then evaluate a different map."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
from shelf_radio import ShelfRadio


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0,str(WORK/"warehouse_colab_pilot"))
import ownership

SPEC = json.loads((HERE/"protocol.json").read_bytes())
HELDOUT = (HERE/"heldout_layout.txt").read_text(encoding="ascii").strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def frozen_components():
    ns, robot, _ = ownership.load_controller()
    with ZipFile(ownership.PILOT) as archive:
        receipt = archive.read("results.json")
    assert digest(receipt) == ownership.SPEC["fitted_receipt_sha256"]
    return ns, robot, json.loads(receipt)["training_counts"]


@lru_cache(maxsize=1)
def source_receipt():
    files = [HERE/name for name in ("protocol.json","heldout_layout.txt","run.py","shelf_radio.py","native_radio.py")]
    paths = files + [WORK/"warehouse_colab_pilot/ownership.py", ownership.NOTEBOOK, ownership.PILOT]
    return {p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in paths}


def json_digest(value):
    return digest(json.dumps(value,sort_keys=True).encode())


def map_text(raw):
    return "\n".join("".join("g" if (x,y) in raw.goals else "." if h else "X" for x,h in enumerate(row)) for y,row in enumerate(raw.highways))


def run_episode(split, seed, arm, family, window):
    path = HERE/"runs"/split/f"{seed}-{arm}.npz"
    key = json_digest(source_receipt())
    if path.exists():
        with np.load(path,allow_pickle=False) as stored:
            row = json.loads(stored["row"].item())
            assert (row["source_receipt"],row["seed"],row["arm"],row["window"]) == (key,seed,arm,window)
            assert all(digest(stored[n].tobytes()) == row[n+"_sha256"] for n in ("actions","events","rewards"))
            return row["deliveries"]
    ns, robot_type, counts = frozen_components()
    kwargs = {"layout":HELDOUT} if split == "heldout" else {}
    env = ns["gym"].make("rware-small-4ag-v2",disable_env_checker=True,observation_type=ns["ObservationType"].DICT,
                         reward_type=ns["RewardType"].GLOBAL,sensor_range=2,request_queue_size=4,max_steps=500,
                         max_inactivity_steps=500,normalised_coordinates=False,msg_bits=0,**kwargs)
    try:
        obs,_ = env.reset(seed=seed)
        raw = env.unwrapped
        geometry = map_text(raw)
        assert (geometry == HELDOUT) == (split == "heldout")
        layout = ns["Layout"](raw.highways.copy(),raw.goals)
        assert len(layout.racks) == 80 and len(layout.goals) == 2
        raw.request_queue = ns["ScoredQueue"](raw.request_queue)
        dispatch = ns["Dispatch"](False)
        dispatch.counts[:] = counts
        robots = [robot_type(i,layout) for i in range(4)]
        for robot in robots:
            robot.dispatch = dispatch
        def queue():
            return [s.id for s in raw.request_queue]
        initial = json_digest([geometry,raw.grid.tolist(),queue(),[int(a.dir.value) for a in raw.agents]])
        mechanism_seed = seed+281703
        ckpt = 6201+(seed-SPEC["heldout"]["first_seed"])%8 if family=="native" else None
        if family == "native":
            import torch
            from native_radio import NativeRadio
            torch.set_num_threads(1)
            radio = NativeRadio(ckpt,mechanism_seed)
        else:
            radio = ShelfRadio(family,mechanism_seed,layout,window or 1)
        actions = np.empty((500,4),np.uint8)
        events = np.empty(500,np.uint8)
        rewards = np.empty((500,4),np.float32)
        per_step = np.zeros((500,5),np.int32)
        signal_keys = ["broadcasts","nonblank","genuine_nonblank","semantic_hits","admitted"]
        replacement_log = []
        metrics = Counter()
        for t in range(500):
            patches = [ns["read_patch"](o,layout) for o in obs]
            if family == "native":
                peer,edges = radio.step(obs,t/500,raw.grid_size,layout.racks)
                step_stats = {"admitted":edges,"broadcasts":4}
                metrics["edges"] += edges
            else:
                peer,step_stats = radio.step(patches,t)
            per_step[t] = [step_stats.get(k,0) for k in signal_keys]
            metrics.update(step_stats)
            for i,(view,occupied) in enumerate(patches):
                actions[t,i] = robots[i].decide(obs[i],view,occupied,peer[i],"assigned",t)
            snapshot = queue()
            raw.request_queue.replacements.clear()
            obs,reward,term,trunc,_ = env.step(tuple(map(int,actions[t])))
            changes = raw.request_queue.replacements
            assert bool(term or trunc) == (t==499)
            for slot,old,new in changes:
                assert snapshot[slot]==old and new not in snapshot
                snapshot[slot]=new
                replacement_log.append((t,slot,old,new))
            assert snapshot == queue() and all(r == len(changes) for r in reward)
            events[t],rewards[t] = len(changes),reward
        assert all(int(per_step[:,i].sum())==metrics[k] for i,k in enumerate(signal_keys))
        assert metrics["broadcasts"] == 4*window
        row = dict(seed=seed,arm=arm,window=window,source_receipt=key,layout_sha=digest(geometry.encode()),
                   initial=initial,mechanism_seed=mechanism_seed,checkpoint_seed=ckpt,deliveries=int(events.sum()),
                   checkpoint_sha256=radio.checkpoint_sha256 if family=="native" else None,
                   **{k+"_sha256":digest(a.tobytes()) for k,a in (("actions",actions),("events",events),("rewards",rewards))},
                   **metrics)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary,actions=actions,events=events,rewards=rewards,row=json.dumps(row),
                            signal_counts=per_step,signal_keys=np.array(signal_keys),replacements=np.array(replacement_log,dtype=np.int32).reshape(-1,4))
        temporary.replace(path)
        return row["deliveries"]
    finally:
        env.close()


def run_seed(args):
    split,seed,conditions = args
    return {arm:run_episode(split,seed,arm,family,window) for arm,family,window in conditions}


def collect(split, conditions, workers):
    (HERE/"runs"/split).mkdir(parents=True,exist_ok=True)
    section = SPEC["development" if split=="dev" else split]
    seeds = range(section["first_seed"],section["first_seed"]+section["count"])
    totals = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(run_seed,[(split,s,conditions) for s in seeds]),1):
            totals.update(rows)
            if i%4 == 0:
                print(f"{split}: {i}/{len(seeds)} matched resets verified",flush=True)
    return totals


def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    dev=SPEC["development"]
    packet={"sources":source_receipt(),"python":sys.version,"versions":{n:version(n) for n in
            ("rware","gymnasium","networkx","numpy","PyYAML","torch","scipy")}}
    (HERE/"run_manifest.json").write_text(json.dumps(packet,indent=2),encoding="utf-8")
    profiles=[(f"{p}_{w}",p,w) for p in dev["radios"] for w in dev["windows"]]
    totals=collect("dev",profiles,args.workers)
    select={p+"_w":max(dev["windows"],key=lambda w:totals[f"{p}_{w}"]) for p in dev["radios"]}
    select.update(development_totals=dict(totals),source_receipt=json_digest(source_receipt()))
    lock = HERE/"selection.json"
    if lock.exists():
        assert json.loads(lock.read_bytes())==select
    else:
        lock.write_text(json.dumps(select,indent=2),encoding="utf-8")
    rr,g=select["rr_w"],select["gaussian_w"]
    print("Development frozen:",select,flush=True)
    profiles=[("masked","masked",0),("clean_dense","clean_dense",500),("native","native",500),("rr","rr",rr),
              ("gaussian","gaussian",g),("scramble","scramble",rr),("clean_rr_slot","clean_slot",rr),
              ("clean_gaussian_slot","clean_slot",g),("same_clock_rr","rr",500)]
    assert [arm for arm,_,_ in profiles]==SPEC["heldout"]["arms"]
    totals=collect("heldout",profiles,args.workers)
    print("Held-out totals:",dict(totals),flush=True)


if __name__=="__main__":
    main()
