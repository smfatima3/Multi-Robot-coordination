"""Collect matched per-start receipts and separate development, validation and final tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

from analysis import ARMS, analyze, build_design
from gates import admit, fit
from sim import simulate


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOADS = ("moderate", "peak")
BASES = dict(train=2200000, validation=2300000, competence=2400000, e1=2500000, e2=2600000, e3=2700000)
DEV_N = 48


def binary(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def fixed(path, content):
    if path.exists():
        assert json.loads(path.read_bytes()) == content, f"Frozen file differs: {path}"
    else:
        write(path, binary(content))


def inputs():
    parent = ROOT / "work/continuous_transfer/lock.json"
    inherited = json.loads(parent.read_bytes())["manifest"]["sources"]
    for name, digest in inherited.items():
        assert sha((ROOT/name).read_bytes()) == digest, name
    extra = ["work/continuous_transfer/lock.json", "outputs/RSS_full_paper_experiment_plan.txt"]
    extra.extend("work/deadline_rss_v2/" + n for n in ("sim.py","gates.py","runner.py","analysis.py","protocol.json"))
    return {**inherited, **{n:sha((ROOT/n).read_bytes()) for n in extra}}


def result(episode):
    due = [j for j in episode["jobs"] if j["due"] <= 500]
    assert all(j["completion"] == -1 or j["release"] < j["completion"] <= 500 for j in episode["jobs"])
    return dict(on=sum(0 <= j["completion"] <= j["due"] for j in due), due=len(due),
                volume=len(episode["events"]), offered=len(episode["jobs"]),
                admitted=sum(x["admit"] for x in episode["slots"]),
                received=sum(x["received"] for x in episode["slots"]))


def compute(task):
    split,layout,load,controller,seed,model,gate,source = task
    arms = ARMS if split in ("validation","e2","competence") else (
        ("masked","all",gate,"proposed") if split=="e3" else ("masked",))
    originals = {a:simulate(seed,layout,load,controller,a,model) for a in arms}
    base = originals["masked"]
    assert all(o["initial"]==base["initial"] and o["workload_hash"]==base["workload_hash"] for o in originals.values())
    decisions = []
    forks = {}
    late = 0
    jobs = {j["id"]: j for j in base["jobs"]}
    if split in ("train","validation","e1"):
        for s in base["slots"]:
            if not s["eligible"] or s["focal"] < 0:
                continue
            t,i,j = s["t"],s["i"],jobs[s["focal"]]
            assert j["due"] > t and (j["completion"]<0 or j["completion"]>t)
            if j["due"] > 500:
                late += 1
                continue
            # Empty incoming set induces the exact masked continuation. Run a
            # deterministic subset of blanks anyway to verify that invariant.
            opened = base
            if s["available"] or (seed+t+i)%97 == 0:
                opened = simulate(seed,layout,load,controller,"masked",model,(t,i,True))
                assert opened["initial"] == base["initial"] and opened["workload_hash"]==base["workload_hash"]
                assert base["actions"][:8*t] == opened["actions"][:8*t]
                assert [e for e in base["events"] if e[0]<=t] == [e for e in opened["events"] if e[0]<=t]
                if not s["available"]:
                    assert base["actions"] == opened["actions"] and base["events"] == opened["events"]
                forks[f"{t}-{i}"] = opened
            other = next(v for v in opened["jobs"] if v["id"]==j["id"])
            y0 = int(0<=j["completion"]<=j["due"])
            y1 = int(0<=other["completion"]<=other["due"])
            delta = result(opened)["on"] - result(base)["on"]
            decisions.append({**{n:s[n] for n in ("t","i","focal","known","slack","distance","capacity","eligible")},
                              "effect": y1-y0, "baseline_late":1-y0, "on_open":y1, "on_masked":y0,
                              "other_on_delta":delta-y1+y0, "team_volume_delta":len(opened["events"])-len(base["events"]),
                              "available":s["available"]})
    doc=dict(layout=layout,load=load,controller=controller,seed=seed,split=split,source=source,
             arms={a:result(o) for a,o in originals.items()},decisions=decisions,outside_horizon=late,
             competitive=base["competitive"],disagreements=base["disagreements"],
             workload_hash=base["workload_hash"],initial=base["initial"],
             runtime=dict(python=platform.python_version(), platform=sys.platform,
                          packages={p:version(p) for p in ("rware","numpy","gymnasium","networkx","PyYAML")}))
    evidence=gzip.compress(binary(dict(arms=originals,forks=forks)),compresslevel=3,mtime=0)
    doc["evidence_sha256"]=sha(evidence)
    return doc,evidence


def paths(split,layout,load,controller,seed):
    filename=f"{layout}-{load}-{controller}-{seed}"
    return HERE/"runs"/split/(filename+".json"), HERE/"traces"/split/(filename+".json.gz")


def accept(reply):
    d,e = reply
    assert sha(e)==d["evidence_sha256"]
    p,ep=paths(*(d[k] for k in ("split","layout","load","controller","seed")))
    write(ep,e)
    write(p,binary(d))


def run_split(split,n,model,design,backend,workers,executor,key):
    pairs=[("original","original")]
    if split=="competence":
        pairs=[("original","congestion")]
    if split=="e3":
        pairs=[(lay,ctl) for lay in ("original","new") for ctl in ("original","congestion")]
    tasks=[]
    expected=[]
    for ix in range(n):
        for k,(lay,ctl) in enumerate(pairs):
            for h,load in enumerate(LOADS):
                seed=BASES[split]+10000*(2*k+h)+ix
                p,e=paths(split,lay,load,ctl,seed)
                expected.append(p)
                if p.exists() and e.exists():
                    old=json.loads(p.read_bytes())
                    assert old["source"]==key and old["evidence_sha256"]==sha(e.read_bytes())
                    continue
                tasks.append((split,lay,load,ctl,seed,model,design.get("best_gate"),key))
    if tasks:
        print(f"{split}: collecting {len(tasks)} start blocks using {backend}",flush=True)
        if backend=="modal":
            from remote import worker
            it=worker.map(tasks,order_outputs=False)
        else:
            it=executor.map(compute,tasks)
        for count,reply in enumerate(it,1):
            accept(reply)
            if count%32==0 or count==len(tasks):
                print(f"{split}: {count}/{len(tasks)} new receipts",flush=True)
    return [json.loads(p.read_bytes()) for p in expected]


def pipeline(backend,workers,stage):
    source=inputs()
    key=sha(binary(source))
    fixed(HERE/"source.json",dict(files=source,key=key))
    if backend=="modal":
        from remote import app
        import modal
        context=app.run()
    else:
        context=ProcessPoolExecutor(max_workers=workers)
    with context as pool:
        train=run_split("train",DEV_N,None,{},backend,workers,pool,key)
        model=fit([r for d in train for r in d["decisions"]])
        fixed(HERE/"model.json",model)
        if stage=="train":
            return
        mkey=sha(binary([key,model]))
        val=run_split("validation",DEV_N,model,{},backend,workers,pool,mkey)
        second=run_split("competence",16,model,{},backend,workers,pool,mkey)
        design=build_design(val+second,model)
        masked=[d["arms"]["masked"]["volume"] for d in second]
        design["competence"] = dict(mean=sum(masked)/len(masked),different_choices=sum(d["disagreements"] for d in second),
                                    competing_choices=sum(d["competitive"] for d in second))
        lock=dict(design=design,model_sha256=sha(binary(model)),sources=key,
                  validation_files=[sha(binary(d)) for d in val+second],
                  development_files=[sha(binary(d)) for d in train])
        fixed(HERE/"lock.json",lock)
        print("Frozen counts per load",*[design["n_"+e] for e in ("e1","e2","e3")],
              "comparison",design["best_gate"],"competence",design["competence"],flush=True)
        if stage=="lock":
            return
        for e in ("e1","e2","e3"):
            run_split(e,design["n_"+e],model,design,backend,workers,pool,sha(binary(lock)))
    final=analyze(HERE)
    print("Primary decisions",final["primary_pass"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend",choices=("local","modal"),default="local")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--stage",choices=("train","lock","all"),default="all")
    args=ap.parse_args()
    pipeline(args.backend,args.workers,args.stage)
