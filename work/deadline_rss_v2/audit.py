"""Independently reconstruct the due-order, focal-order and throughput outcomes."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import time

from gates import admit, _plan
from runner import HERE, ROOT, BASES, DEV_N, LOADS, paths, inputs, binary
from sim import simulate


def verify_trajectory(o):
    jobs=o["jobs"]
    key={j["id"]:j for j in jobs}
    assert len(key)==len(jobs)==len({j["shelf"] for j in jobs})
    actions=bytes.fromhex(o["actions"])
    assert len(actions)==2000 and max(actions)<=4 and hashlib.sha256(actions).hexdigest()==o["actions_hash"]
    events=sorted((j["completion"],j["id"],j["shelf"]) for j in jobs if j["completion"]>=0)
    assert events==sorted(tuple(e) for e in o["events"])
    assert all(j["completion"]==-1 or j["release"]<j["completion"]<=500 for j in jobs)
    due=[j for j in jobs if j["due"]<=500]
    timely=sum(0<=j["completion"]<=j["due"] for j in due)
    assert len(o["slots"])==20
    for s in o["slots"]:
        eligible_jobs=(j for j in jobs if j["owner"]==s["i"] and j["release"]<=s["t"]<j["due"]
                       and (j["completion"]<0 or j["completion"]>s["t"]))
        focal=min(eligible_jobs,key=lambda j:(j["due"],j["id"]),default=None)
        assert s["focal"]==(focal["id"] if focal else -1)
        assert s["received"]==(s["available"] if s["admit"] else 0)
    return timely,len(due),len(events)


def main():
    lock=json.loads((HERE/"lock.json").read_bytes())
    model=json.loads((HERE/"model.json").read_bytes())
    assert hashlib.sha256(binary(inputs())).hexdigest()==lock["sources"]
    assert hashlib.sha256(binary(model)).hexdigest()==lock["model_sha256"]
    analysis=json.loads((HERE/"analysis.json").read_bytes())
    counter=Counter()
    summaries=defaultdict(Counter)
    lateness=defaultdict(list)
    strata=Counter()
    replayed=set()
    bench=[]
    for path in sorted((HERE/"runs").glob("*/*.json")):
        d=json.loads(path.read_bytes())
        split,layout,load,ctl,seed=[d[n] for n in ("split","layout","load","controller","seed")]
        strata[split,layout,load,ctl]+=1
        if split in ("e1","e2","e3"):
            rel=str(path.relative_to(HERE))
            assert hashlib.sha256(path.read_bytes()).hexdigest()==analysis["receipts"][rel]
            assert d["source"]==hashlib.sha256(binary(lock)).hexdigest()
        evidence=paths(split,layout,load,ctl,seed)[1].read_bytes()
        assert hashlib.sha256(evidence).hexdigest()==d["evidence_sha256"]
        trace=json.loads(gzip.decompress(evidence))
        originals=trace["arms"]
        ref=originals["masked"]
        row_table={(v["t"],v["i"]):v for v in d["decisions"]}
        assert len(row_table)==len(d["decisions"])
        for a,o in originals.items():
            on,due,total=verify_trajectory(o)
            assert [on,due,total]==[d["arms"][a][n] for n in ("on","due","volume")]
            assert o["initial"]==ref["initial"] and o["workload_hash"]==ref["workload_hash"]
            assert [[j[k] for k in ("id","shelf","due","release","owner")] for j in ref["jobs"]]==[
                [j[k] for k in ("id","shelf","due","release","owner")] for j in o["jobs"]]
            for s in o["slots"]:
                assert s["admit"]==bool(admit(a,s,model,seed,s["t"],s["i"]))
            counter["arm_trajectories"]+=1
            if split in ("e2","e3"):
                label=(split,layout,ctl,load,a)
                stats=summaries[label]
                stats.update(dict(starts=1,on=on,due=due,volume=total,packets=20,
                                  admissions=sum(s["admit"] for s in o["slots"]),
                                  nonblank_received=sum(s["received"] for s in o["slots"])))
                for j in o["jobs"]:
                    if j["due"]>500:
                        continue
                    if j["completion"]<0:
                        stats["due_unserved"]+=1
                    else:
                        lateness[label].append(max(0,j["completion"]-j["due"]))
        if split in ("e1","train","validation"):
            keyed={j["id"]:j for j in ref["jobs"]}
            for s in ref["slots"]:
                j=keyed.get(s["focal"])
                k=(s["t"],s["i"])
                included=s["eligible"] and j is not None and j["due"]<=500
                assert included == (k in row_table)
                if not included:
                    continue
                fork=trace["forks"].get(f"{k[0]}-{k[1]}")
                if not fork:
                    assert s["available"]==0
                    fork=ref
                else:
                    verify_trajectory(fork)
                    assert fork["workload_hash"]==ref["workload_hash"]
                    assert fork["actions"][:8*k[0]]==ref["actions"][:8*k[0]]
                    assert [x for x in fork["events"] if x[0]<=k[0]]==[x for x in ref["events"] if x[0]<=k[0]]
                    for fs in fork["slots"]:
                        assert fs["admit"]==((fs["t"],fs["i"])==k)
                    counter["replayed_single_slot_forks"]+=1
                done=next(v for v in fork["jobs"] if v["id"]==j["id"])
                y,y0=int(0<=done["completion"]<=j["due"]),int(0<=j["completion"]<=j["due"])
                r=row_table[k]
                assert (y-y0,y,y0)==(r["effect"],r["on_open"],r["on_masked"])
                if split=="e1":
                    counter["e1_opportunities"]+=1
                    counter["e1_blank"]+=int(s["available"]==0)
                    counter["e1_saved"]+=int(y>y0)
                    counter["e1_lost"]+=int(y<y0)
                if split=="validation" and len(bench)<256:
                    bench.append((seed,s))
        if split in ("e1","e2","e3") and (split,layout,ctl,load) not in replayed:
            a="proposed" if "proposed" in originals else "masked"
            replay=simulate(seed,layout,load,ctl,a,model)
            assert binary(replay)==binary(originals[a]),(path,a)
            replayed.add((split,layout,ctl,load))
        counter["start_files"]+=1
    for (sp,lay,load,ctl),v in strata.items():
        assert v==(16 if sp=="competence" else DEV_N if sp in ("train","validation") else lock["design"]["n_"+sp])
    counter["fresh_full_replays"]=len(replayed)
    detail={}
    for label,stats in summaries.items():
        delays=lateness[label]
        vals=dict(stats)
        vals["median_tardiness_among_served_due_requests"]=median(delays) if delays else None
        vals["late_served"]=stats["due"]-stats["due_unserved"]-stats["on"]
        detail["/".join(label)]=vals
    times={}
    for a in ("proposed","planner"):
        _plan.cache_clear()
        measured=[]
        for seed,s in bench:
            start=time.perf_counter_ns()
            admit(a,s,model,seed,s["t"],s["i"])
            measured.append(time.perf_counter_ns()-start)
        times[a]=dict(median_microseconds=median(measured)/1000,mean_microseconds=sum(measured)/len(measured)/1000,
                      count=len(measured))
    assert lock["design"]["competence"]["mean"]>=5 and lock["design"]["competence"]["different_choices"]>0
    rollup=dict(counts=dict(counter),strata={"/".join(k):v for k,v in strata.items()},statistics=detail,
                decision_latency_local_validation=times,primary_outcome=analysis["primary_pass"])
    (HERE/"audit.json").write_bytes(binary(rollup))
    print(dict(counter),analysis["primary_pass"],flush=True)


if __name__=="__main__":
    main()
