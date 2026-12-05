"""Validation-only sample sizing and start-cluster inference for the three frozen studies."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from gates import admit, score, simple_score


HERE = Path(__file__).resolve().parent
ARMS = ("masked", "all", "local", "urgent", "random", "proposed", "planner", "clean")
COMPETING = ("local", "urgent", "planner", "random")
SIMPLE = ("local", "urgent", "lateness")
ALPHA = .05
BOOTS = 10000
E1_NAMES = ("high_focal_benefit", "low_focal_benefit", "high_minus_low", "high_minus_matched_simple")
CORE_E1 = (0, 2, 3)


def ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def groups(docs):
    out = defaultdict(list)
    for doc in docs:
        out[(doc["layout"], doc["load"])].append(doc)
    return [sorted(items, key=lambda d: d["seed"]) for _, items in sorted(out.items())]


def selected_simple(summary):
    """Expected effect of an exactly coverage-matched assignment with uniform tie handling."""
    target = summary[..., 1:2]
    counts = summary[..., 6::2]
    effects = summary[..., 7::2]
    before = counts.cumsum(axis=-1) - counts
    selected = np.clip(target - before, 0., counts)
    fraction = np.divide(selected, counts, out=np.zeros_like(selected), where=counts > 0)
    return (effects * fraction).sum(axis=-1)


def prediction_matrices(docs, model, comparator):
    matrices, detail = [], []
    for stratum in groups(docs):
        cases = []
        n_rows = 0
        for idx, doc in enumerate(stratum):
            for row in doc.get("decisions", []):
                if not row["eligible"] or row["focal"] < 0:
                    continue
                n_rows += 1
                w = float(row.get("weight", 1 / row.get("inclusion_probability", 1)))
                y = float(row["effect"])
                assert w >= 1 and y in (-1, 0, 1)
                a = int(admit("proposed", row, model, doc["seed"], row["t"], row["i"]))
                v = float(simple_score(comparator, row, model))
                pred = float(score(row, model))
                assert np.isfinite(v) and np.isfinite(pred)
                cases.append((idx, w, y, a, v, pred))
        levels = {key: pos for pos, key in enumerate(sorted({case[4] for case in cases}, reverse=True))}
        matrix = np.zeros((len(stratum), 6 + 2 * len(levels)))
        for idx, w, y, a, v, pred in cases:
            matrix[idx, :6] += w * np.array([1, a, y, a*y, a*pred, (1-a)*pred])
            k = 6 + 2 * levels[v]
            matrix[idx, k:k+2] += w * np.array([1, y])
        matrices.append(matrix)
        detail.append(dict(layout=stratum[0]["layout"], load=stratum[0]["load"], starts=len(stratum),
                           eligible_rows=n_rows, weighted_opportunities=float(matrix[:, 0].sum()),
                           high_starts=int((matrix[:, 1] > 0).sum()),
                           low_starts=int((matrix[:, 0] > matrix[:, 1]).sum())))
    return matrices, detail


def pred_stat(sums):
    first = sum(s[..., :6] for s in sums)
    n, hi, y, yhi = [first[..., k] for k in range(4)]
    high, low = ratio(yhi, hi), ratio(y-yhi, n-hi)
    simple = ratio(sum(selected_simple(s) for s in sums), hi)
    return np.stack([high, low, high-low, high-simple], axis=-1)


def policy_matrices(docs, competitors):
    matrices = []
    for stratum in groups(docs):
        rows = []
        for doc in stratum:
            proposed = doc["arms"]["proposed"]
            values = [float(proposed["due"]), 1.]
            for c in competitors:
                arm = doc["arms"][c]
                assert arm["due"] == proposed["due"] and arm["due"] > 0
                values += [proposed["on"]-arm["on"], proposed["volume"]-arm["volume"]]
            rows.append(values)
        matrices.append(np.asarray(rows, dtype=float))
    return matrices


def policy_stat(sums):
    s = sum(sums)
    out = []
    for k in range(2, s.shape[-1], 2):
        out.extend([ratio(s[..., k], s[..., 0]), ratio(s[..., k+1], s[..., 1])])
    return np.stack(out, axis=-1)


def shape_stats(matrices, statistic):
    sums = [m.sum(axis=0) for m in matrices]
    estimate = statistic(sums)
    # Each matrix row represents a complete independent paired start.
    # Within-stratum delete-one keeps stratum representation fixed using reweighting.
    residuals = []
    for h, m in enumerate(matrices):
        n = len(m)
        if n < 2:
            raise ValueError("Power sizing requires at least two validation starts per stratum")
        leave = list(sums)
        leave[h] = (sums[h] - m) * n/(n-1)
        samples = statistic(leave)
        pseudo = (n-1)*(estimate - samples)
        finite = np.isfinite(pseudo)
        # Empty score strata and unidentified statistics remain flagged in design.
        col_mean = ratio(np.where(finite, pseudo, 0).sum(axis=0), finite.sum(axis=0))
        residuals.append(np.where(finite, pseudo - col_mean, 0))
    return estimate, residuals


def power_size(matrices, stat, indices, alternatives, bounds, point_margins, floors, rng):
    """Empirical validation-cluster bootstrap at declared alternatives; analytical critical values for sizing."""
    observed, residuals = shape_stats(matrices, stat)
    dim = len(indices)
    residuals = [r[:, indices] for r in residuals]
    v = sum(r.var(axis=0, ddof=1) for r in residuals)
    # Variance floor and a modest pilot inflation protect against exact-zero pilot variance.
    # Floors are on sqrt(n per stratum)*SE, before 15% inflation.
    var = np.maximum(v, np.square(floors)) * 1.15**2
    extra = np.sqrt(np.maximum(0, var-v))
    z = NormalDist().inv_cdf(1-ALPHA/(2*dim))
    attempts = []
    for n in (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
        sims = 2500
        noise = np.zeros((sims, dim))
        for r in residuals:
            draws = rng.multinomial(n, np.full(len(r), 1/len(r)), size=sims)
            noise += draws @ r / n * np.sqrt(len(r)/(len(r)-1))
        noise += rng.normal(size=noise.shape) * extra / np.sqrt(n)
        val = np.asarray(alternatives) + noise
        pass_ci = val - z*np.sqrt(var/n) > bounds
        pass_point = val >= point_margins
        p = (pass_ci & pass_point).all(axis=1).mean()
        attempts.append([n, round(float(p), 4)])
        if p >= .80:
            break
    return dict(n=n, achieved=bool(p >= .80),
                usable_pilot_estimates=bool(np.isfinite(observed[indices]).all()), power_curve=attempts,
                design_alternative=list(alternatives), boundary=list(bounds),
                effective_standard_deviation=var**.5, validation_starts=[len(m) for m in matrices])


def build_design(validation_docs, model):
    docs = [d for d in validation_docs if d["controller"] == "original"]
    if not docs:
        raise ValueError("No original-controller validation cases")
    by_arm = {arm: sum(d["arms"][arm]["on"] for d in docs) for arm in COMPETING}
    best_gate = max(COMPETING, key=lambda arm: by_arm[arm])
    ranks = {}
    for arm in SIMPLE:
        mats, _ = prediction_matrices(docs, model, arm)
        n_hi = sum(m[:, 1].sum() for m in mats)
        ranks[arm] = (sum(selected_simple(m.sum(axis=0)) for m in mats)/n_hi if n_hi else None)
    best_simple = max(SIMPLE, key=lambda arm: -100 if ranks[arm] is None else ranks[arm])
    mats, exposure = prediction_matrices(docs, model, best_simple)
    rng = np.random.default_rng(891235)
    p1 = power_size(mats, pred_stat, list(CORE_E1), [.10,.10,.07], np.zeros(3),
                    np.zeros(3), [.12,.18,.12], rng)
    # Require expected 12 independent starts per group per stratum, using add-one smoothing.
    exposure_n = max(int(np.ceil(12 * (d["starts"]+2)/(min(d["high_starts"],d["low_starts"])+1)))
                     for d in exposure)
    p1["n"] = max(exposure_n, p1["n"])
    p1["minimum_per_group_starts_per_stratum"] = 12
    competitors = ["all",best_gate,"masked"]
    m2 = policy_matrices(docs, competitors)
    indices = [0,1,2,3,4]
    p2 = power_size(m2, policy_stat, indices, [.08,0,.08,0,.08], np.array([0,-1,0,-1,0]),
                    np.array([.05,-1e6,.05,-1e6,0]), [.09,1.5,.09,1.5,.09], rng)
    transfer_proxy = [d for d in validation_docs if d["controller"] == "congestion"
                      and all(a in d.get("arms", {}) for a in ["proposed",best_gate])]
    m3 = policy_matrices(transfer_proxy or docs, [best_gate])
    p3 = power_size(m3, policy_stat, [0,1], [.08,0], np.array([0,-1]), np.array([0,-1e6]),
                    [.09,1.5], rng)
    return jsonable(dict(best_gate=best_gate, best_simple=best_simple, n_e1=p1["n"], n_e2=p2["n"],
                         n_e3=p3["n"], validation_gate_counts=by_arm, validation_simple_values=ranks,
                         e1_validation_exposure=exposure, power={"e1":p1,"e2":p2,"e3":p3},
                         transfer_power_proxy="validation congestion" if transfer_proxy else "validation original",
                         power_note="2500 pilot cluster draws at declared alternatives, variance floor and 15% inflation; fixed n per load in each controller-layout cell; power projected, not guaranteed; no held-out input."))


def bootstrap(matrices, stat, seed):
    rng = np.random.default_rng(seed)
    center = stat([m.sum(axis=0) for m in matrices])
    reps = []
    for offset in range(0, BOOTS, 250):
        groupsums=[]
        for m in matrices:
            n = len(m)
            weights = rng.multinomial(n, np.full(n, 1/n), size=min(BOOTS-offset,250))
            groupsums.append(weights @ m)
        reps.append(stat(groupsums))
    return center, np.concatenate(reps)


def describe(center, replicates, family):
    if not np.isfinite(center) or not np.all(np.isfinite(replicates)):
        return dict(mean=float(center) if np.isfinite(center) else None, lo=None, hi=None,
                    undefined_resamples=int((~np.isfinite(replicates)).sum()))
    q = ALPHA/(2*family)
    lo, hi = np.quantile(replicates,[q,1-q])
    return dict(mean=float(center),lo=float(lo),hi=float(hi))


def policy_results(docs, competitors, design, exp, seed):
    mats=policy_matrices(docs,competitors)
    center,rep=bootstrap(mats,policy_stat,seed)
    output={}
    conditions=[]
    for j,c in enumerate(competitors):
        for k,key in enumerate(("on","volume")):
            primary=(exp=="e2" and (key=="on" or c!="masked")) or (exp=="e3primary" and c==design["best_gate"])
            family=(5 if exp=="e2" else 2) if primary else 1
            idx=2*j+k
            d=describe(center[idx],rep[:,idx],family)
            if exp=="e2" and c=="masked" and key=="on":
                required=0
            else:
                required=.05 if (key=="on" and exp=="e2") else -1e6
            if primary:
                conditions.append(bool(d["lo"] is not None and d["lo"] > (0 if key=="on" else -1) and d["mean"] >= required))
            output[c+"_"+key]=dict(**d,primary=primary,coverage=1-ALPHA/family)
    arm_totals={}
    for arm in docs[0]["arms"]:
        items=[d["arms"][arm] for d in docs if arm in d["arms"]]
        assert len(items)==len(docs)
        arm_totals[arm]={k:sum(int(i[k]) for i in items) for k in ("on","due","volume")}
        assert arm_totals[arm]["on"] <= arm_totals[arm]["due"]
    return dict(contrasts=output,totals=arm_totals,pass_all=all(conditions) if conditions else None,n=len(docs))


def jsonable(v):
    if isinstance(v,dict):
        return {k:jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):
        return [jsonable(x) for x in v]
    if isinstance(v,(np.floating,float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v,np.integer):
        return int(v)
    return v


def fmt(d,scale=1):
    if d["lo"] is None:
        return "insufficient exposure"
    return f"{scale*d['mean']:+.3f} [{scale*d['lo']:+.3f}, {scale*d['hi']:+.3f}]"


def analyze(root=None):
    root=Path(root or HERE)
    lock=json.loads((root/"lock.json").read_bytes())
    design=lock.get("design",lock)
    model=json.loads((root/"model.json").read_bytes())
    sets={}
    hashes={}
    for split in ("e1","e2","e3"):
        paths=sorted((root/"runs"/split).glob("*.json"))
        docs=[json.loads(p.read_bytes()) for p in paths]
        if not docs:
            raise ValueError(f"Missing {split} cases")
        cells=Counter((d["layout"],d["load"],d["controller"]) for d in docs)
        assert len(set((d["layout"],d["seed"],d["controller"],d["load"]) for d in docs))==len(docs)
        assert all(v==design["n_"+split] for v in cells.values()), (split,cells)
        assert len(cells)==(8 if split=="e3" else 2), (split,cells)
        sets[split]=docs
        hashes.update({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    assert all(set(x["seed"] for x in sets[a]).isdisjoint(x["seed"] for x in sets[b])
               for a,b in (("e1","e2"),("e1","e3"),("e2","e3")))
    mats,detail=prediction_matrices(sets["e1"],model,design["best_simple"])
    center,rep=bootstrap(mats,pred_stat,286322)
    e1={k:describe(center[j],rep[:,j],3 if j in CORE_E1 else 1) for j,k in enumerate(E1_NAMES)}
    exposure_ok=all(min(d["low_starts"],d["high_starts"])>=12 for d in detail)
    calibration=sum(m[:,:6].sum(axis=0) for m in mats)
    e1["calibration"]={"high_predicted":ratio(calibration[4],calibration[1]).item(),
                       "low_predicted":ratio(calibration[5],calibration[0]-calibration[1]).item()}
    e1["exposure"]=detail
    e1["pass_all"]=bool(exposure_ok and all(e1[E1_NAMES[j]]["lo"] is not None and e1[E1_NAMES[j]]["lo"]>0 for j in CORE_E1))
    competitors=["all",design["best_gate"],"masked"]
    e2=policy_results(sets["e2"],competitors,design,"e2",286323)
    e3={}
    for layout,controller in sorted({(d["layout"],d["controller"]) for d in sets["e3"]}):
        docs=[d for d in sets["e3"] if (d["layout"],d["controller"])==(layout,controller)]
        primary=layout=="new" and controller=="congestion"
        e3[layout+"_"+controller]=policy_results(docs,competitors,design,"e3primary" if primary else "secondary",286324)
    assert "new_congestion" in e3
    results=jsonable(dict(design=design,e1=e1,e2=e2,e3=e3,receipts=hashes,bootstrap_replicates=BOOTS,
                          primary_pass=[e1["pass_all"],e2["pass_all"],e3["new_congestion"]["pass_all"]]))
    (root/"analysis.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    out=root.parents[1]/"outputs"/"deadline_clock_revision"
    out.mkdir(parents=True,exist_ok=True)
    lines=["Prospective warehouse deadline experiments, corrected elapsed-time clock","",
           "Releases occur before an action. A completion is credited at the end of the action. The last observable deadline is elapsed time 500.",
           "Private packet clock, local information rules and due-order workload were matched across policies.",
           "Independent uncertainty unit: paired simulator start, resampled within each load and layout.",
           "Confirmatory intervals use two-sided Bonferroni-adjusted paired start bootstrap percentiles within each experiment; secondary intervals are pointwise.",
           "Statistical feasibility estimates are conditional on development data, fixed dispatchers and fixed geometries.",
           "",f"Experiment 1. Pre-read predictions, {len(sets['e1'])} starts. Paired on-time changes in percentage points."]
    for k in E1_NAMES:
        lines.append(f"{k}  {fmt(e1[k],100)}")
    for d in detail:
        lines.append(f"{d['layout']} {d['load']}: sample rows {d['eligible_rows']}; high exposure starts {d['high_starts']}; low exposure starts {d['low_starts']}.")
    lines.append(f"Experiment 1 passed: {e1['pass_all']}.")
    tex=[r"\begin{tabular}{llrrr}",r"Study & Policy & On time & Due & All completions \\",r"\hline"]
    for label,stats in [("E2",e2),*e3.items()]:
        lines.extend(["",f"{label}, {stats['n']} paired starts.","Arm | On time | Due | Total completions"])
        for arm,vals in stats["totals"].items():
            values=[str(vals[k]) for k in ("on","due","volume")]
            lines.append(" | ".join([arm]+values))
            tex.append(" & ".join([label.replace("_",r"\_"),arm]+values)+r" \\")
        for k,d in stats["contrasts"].items():
            lines.append(f"Proposed minus {k}: {fmt(d,100 if k.endswith('_on') else 1)}.")
        if stats["pass_all"] is not None:
            lines.append(f"All registered primary requirements passed: {stats['pass_all']}.")
    tex += [r"\hline",r"\end{tabular}"]
    (out/"RSS_deadline_three_experiments.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    (out/"RSS_deadline_three_experiments.tex").write_text("\n".join(tex)+"\n",encoding="utf8")
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    args=parser.parse_args()
    print(analyze(args.root)["primary_pass"])
