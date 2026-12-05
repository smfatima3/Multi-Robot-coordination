"""Independent paired-dispatch receipt audit; no simulator, experiment import, or refitting."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from scipy.stats import binomtest


def bits(rack):
    return tuple(int(j == rack) for j in range(3))


def probs(label, condition):
    if condition == "peer_only":
        return [Fraction(1,4)] * 4
    error = Fraction(1,5) if condition == "local80" else 0
    return [1-error if k == label else error/3 for k in range(4)]


def evidence(reports, channel, rack):
    implied = bits(rack)
    if channel == "masked":
        return 1
    if channel == "clean":
        return int(tuple(reports) == implied)
    return math.prod(Fraction(4 if seen==latent else 1, 5) for seen,latent in zip(reports,implied,strict=True))


def decision(reports, channel, condition, label, ranks):
    weights = [p * evidence(reports,channel,k) for k,p in enumerate(probs(label,condition))]
    assert max(weights) > 0
    return next(k for k in ranks if weights[k] == max(weights))


def analytic():
    # Integrate ties exactly under the uniform rank permutation independently of the experiment RNG.
    joint = defaultdict(Fraction)
    for truth,label,reports in itertools.product(range(4),range(4),itertools.product((0,1),repeat=3)):
        prob = Fraction(1,4) * probs(truth,"local80")[label] * evidence(reports,"private",truth)
        for cond in ("peer_only","local80"):
            posterior = [p * evidence(reports,"private",k) for k,p in enumerate(probs(label,cond))]
            targets = [k for k in range(4) if posterior[k] == max(posterior)]
            # If masking ignores a local label ties are resolved by the SAME rank in both arms.
            for ranks in itertools.permutations(range(4)):
                first = next(k for k in ranks if k in targets)
                fallback = label if cond == "local80" else ranks[0]
                for event,ok in (("private_correct", first==truth),("masked_correct",fallback==truth),
                                 ("target_changed",first!=fallback)):
                    joint[cond,event] += prob*ok/24
    return {"/".join(key):float(p) for key,p in joint.items()}


def verify(path):
    assert __debug__
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        def load(name):
            return json.loads(z.read(name))
        manifest=load("manifest.json")
        assert set(manifest)==set(z.namelist())-{"manifest.json"}
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
        plan,lock,result=map(load,("protocol.json","lock.json","results.json"))
        assert lock["source"]==hashlib.sha256(z.read("experiment.py")+z.read("protocol.json")).hexdigest()
        cfg=plan["sample"]
        ids=cfg["smoke_seeds"] if lock["mode"]=="smoke" else list(range(cfg["first_seed"], cfg["first_seed"]+cfg["count"]))
        assert lock["seeds"]==ids and result["n"]==len(ids)
        assert set(n for n in manifest if n.startswith("cases/"))=={f"cases/{s}.json" for s in ids}
        table=list(csv.DictReader(io.StringIO(z.read("decisions.csv").decode())))
        index={(int(row["seed"]),row["condition"],row["channel"]):row for row in table}
        assert len(index)==len(table)==12*len(ids)
        arms, diffs = defaultdict(Counter),defaultdict(Counter)
        near_overrides = 0
        for seed in ids:
            record=load(f"cases/{seed}.json")
            s=record["scenario"]
            assert s["seed"]==seed
            truth=s["truth"]
            routes={r["first"]:r for r in record["routes"]}
            assert len(record["routes"])==4 and set(routes)==set(range(4))
            assert len({r["initial"] for r in routes.values()})==1
            for first, rt in routes.items():
                assert rt["scout_bits"]==list(bits(truth)) and 0<rt["steps"]<=110
                assert len(rt["actions"])==rt["steps"] and all(a in range(5) for a in rt["actions"])
                if rt["event"]:
                    step,old,new,rewards=rt["queue_event"]
                    assert old!=new and step==rt["steps"] and rewards==[1]*4
                else:
                    assert rt["steps"]==110 and rt["queue_event"] is None
                assert rt["first_motion"]==(0,3,1,2)[first]
            frames={(r["condition"],r["channel"]):r for r in record["frames"]}
            assert len(record["frames"])==len(frames)==12
            for (cond,channel), f in frames.items():
                encoded=bits(s["donor"] if channel=="unrelated" else truth)
                symbols = list(encoded) if channel=="clean" else [int(b!=shift) for b,shift in zip(encoded,s["flips"],strict=True)]
                recv = None if channel=="masked" else symbols
                assert f["transmitted"]==symbols and f["received"]==recv
                first=decision(recv,channel,cond,truth if cond=="local_exact" else s["cue"],s["ranks"])
                assert first==f["first"] and f["correct"]==int(first==truth)
                rt=routes[first]
                assert f["event"]==rt["event"] and f["steps"]==rt["steps"] and f["first_motion"]==rt["first_motion"]
                assert f["on_time"]==int(rt["event"] and rt["steps"]<=34)
                details=index[seed,cond,channel]
                assert int(details["truth"])==truth and all(int(details[k])==f[k] for k in ("first","first_motion","correct","on_time","event","steps"))
                arm=arms[f"{cond}/{channel}"]
                arm.update(on_time=f["on_time"],eventual=f["event"],first_correct=f["correct"],elapsed=f["steps"])
                if channel=="masked":
                    continue
                masked=frames[cond,"masked"]
                d=f["on_time"]-masked["on_time"]
                counts=diffs[f"{cond}/{channel}-masked"]
                changed=int(first!=masked["first"])
                assert changed or d==0
                counts.update(wins=int(d==1),losses=int(d==-1),ties=int(d==0),
                              changed_target=changed,changed_first_motion=int(f["first_motion"]!=masked["first_motion"]),
                              corrected_target=int(f["correct"]>masked["correct"]),spoiled_target=int(f["correct"]<masked["correct"]),
                              on_time_wins_with_target_change=int(changed and d==1),on_time_losses_with_target_change=int(changed and d==-1))
                near_overrides+=int(cond=="local80" and channel=="private" and first!=s["cue"])
        for name, stats in arms.items():
            elapsed=stats.pop("elapsed")
            expected=result["arms"][name]
            assert all(expected[k]==v for k,v in stats.items())
            assert math.isclose(elapsed/len(ids),expected["mean_censored_steps"])
        for name,delta in diffs.items():
            expected=result["comparisons"][name]
            assert all(expected[k]==v for k,v in delta.items())
            assert math.isclose(expected["mean"],(delta["wins"]-delta["losses"])/len(ids))
            level=.9875 if name in ("local80/private-masked","peer_only/private-masked") else .975
            w,l=[binomtest(delta[k],len(ids)).proportion_ci(confidence_level=level,method="exact") for k in ("wins","losses")]
            assert all(abs(a-b)<1e-9 for a,b in zip(expected["ci"],(w.low-l.high,w.high-l.low),strict=True))
        margin=plan["effect_margin"]
        local,peer=[result["comparisons"][f"{c}/private-masked"]["ci"] for c in ("local80","peer_only")]
        assert result["both_pass"] == ((-margin<local[0] and local[1]<margin) and peer[0]>margin)
        return dict(mode=lock["mode"],verified_resets=len(ids),verified_routes=4*len(ids),
                    verified_frames=12*len(ids),private_overrides_local_cue=near_overrides,
                    known_law_dispatch=analytic())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,nargs="?")
    args=parser.parse_args()
    print(json.dumps(verify(args.archive) if args.archive else analytic(),indent=2))
