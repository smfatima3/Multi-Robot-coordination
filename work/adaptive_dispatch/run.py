"""Exact finite-design evaluation of public-priority Gaussian allocation, with RWARE outcomes."""
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ENV = HERE.parent / "followup" / "two_bay"
SRC = HERE.parent / "v8" / "icra_paper1_experiments" / "src"
sys.path[:0] = [str(ENV), str(SRC)]
import run_probe as robot
from icra_privacy.privacy import per_release_rho_from_window_epsilon, epsilon_from_zcdp, sigma_from_rho

D = json.loads((HERE / "design.json").read_text())


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def physical_outcomes(distances):
    paths = {}
    for geometry in itertools.product(distances,D["scout_sides"],D["courier_headings"]):
        initial_hashes = set()
        for request, choice in itertools.product(range(2),repeat=2):
            scenario = robot.Scenario(*geometry,request,0,choice)
            row = robot.run(scenario,"hidden","independent")
            assert row["first_target"] == choice and row["sender_bit"] == request
            assert row["delivered"] and row["delivery_time"] == row["restricted_time"]
            assert len(row["actions"].split()) == row["delivery_time"]
            initial_hashes.add(row["receiver_obs_sha256"])
            paths[(*geometry,request,choice)] = row
        assert len(initial_hashes) == 1
    return paths


def score_geometry(paths, geometry, request, p):
    good = paths[(*geometry,request,request)]
    bad = paths[(*geometry,request,1-request)]
    return tuple(p*good[k]+(1-p)*bad[k] for k in ("delivery_time","on_time","delivered"))


def accuracy(fraction,rho):
    if fraction == 0:
        return 0.5
    return float(ndtr(1 / sigma_from_rho(2., rho*fraction)))


def choose_fixed(paths, rho):
    records = []
    for f in D["fixed_development_grid"]:
        times = [score_geometry(paths,(d,s,h),order[q],accuracy((f,1-f)[q],rho))[0]
                 for d,s,h,*order,q in itertools.product(D["development_distances"],D["scout_sides"],
                         D["courier_headings"],range(2),range(2),range(2))]
        records.append(dict(fraction_A=f,expected_steps=float(np.mean(times))))
    best = min(records,key=lambda r:r["expected_steps"])["fraction_A"]
    assert best == 0.5
    return best, records


def observed(arm,q,order,noise,rho,fixed):
    """Predict from signed noisy messages. The ground truth is used only after argmax."""
    preferred = D["matched_fraction"]
    if arm in ("best_fixed","cue_matched","shuffled_priority"):
        label = 2*order[q]-1
        if arm == "best_fixed":
            f = (fixed,1-fixed)[q]
        elif arm == "cue_matched":
            f = preferred
        else:
            # The independent priority takes each value exactly equally often.
            f = np.where(noise["preference"]==q,preferred,1-preferred)
        # The other field is independent of the queried order and is marginalized.
        signal = label + noise["fields"][:,q]*np.sqrt(2/(rho*f))
    elif arm == "fixed_reencoded":
        # Two fixed 50/50 releases of the queried sign with independent noise.
        y = 2*order[q]-1 + sigma_from_rho(2.,rho/2)*noise["fields"]
        signal = y.mean(axis=1)
    elif arm == "public_query_only":
        signal = 2*order[q]-1 + sigma_from_rho(2.,rho)*noise["fields"][:,q]
    elif arm == "clean":
        return np.full(len(noise["fields"]),order[q],dtype=int)
    elif arm == "masked":
        return (noise["coin"]>0).astype(int)
    else:
        raise ValueError(arm)
    return (signal>0).astype(int)


def main():
    if not __debug__:
        raise ValueError("Run without python -O")
    dev = physical_outcomes(D["development_distances"])
    test = physical_outcomes(D["evaluation_distances"])
    assert set(dev).isdisjoint(test) and len(dev) == len(test) == 48
    write_rows(HERE/"simulator_trajectories.csv",list(dev.values())+list(test.values()))
    groups = list(itertools.product(D["evaluation_distances"],D["scout_sides"],D["courier_headings"],
                                    range(2),range(2),range(2)))
    draws = D["mc_draws_per_cell"]
    assert draws % 2 == 0
    rng = np.random.default_rng(D["mc_seed"])
    noises = [dict(fields=rng.standard_normal((draws,2)),coin=rng.standard_normal(draws),
                   preference=rng.permutation(np.arange(draws)%2)) for _ in groups]
    summaries, grid, cells = [], [], []
    for eps, W in itertools.product(D["epsilon_values"],D["calibration_release_counts"]):
        rho = per_release_rho_from_window_epsilon(eps,D["delta"],W)
        assert math.isclose(epsilon_from_zcdp(rho*W,D["delta"]),eps,rel_tol=1e-12)
        fixed, grid_rows = choose_fixed(dev,rho)
        grid.extend(dict(epsilon=eps,release_count=W,**r) for r in grid_rows)
        for arm in D["arms"]:
            rows = []
            high = D["matched_fraction"]
            for key,noise in zip(groups,noises,strict=True):
                d,side,heading,a,b,q = key
                order = (a,b)
                p = {"best_fixed":accuracy((fixed,1-fixed)[q],rho), "cue_matched":accuracy(high,rho),
                     "shuffled_priority":(accuracy(high,rho)+accuracy(1-high,rho))/2,
                     "fixed_reencoded":accuracy(1,rho),"public_query_only":accuracy(1,rho),
                     "masked":.5,"clean":1.}[arm]
                t,on_time,delivered = score_geometry(test,(d,side,heading),order[q],p)
                choices = observed(arm,q,order,noise,rho,fixed)
                mc_p = float(np.mean(choices==order[q]))
                mc_t = score_geometry(test,(d,side,heading),order[q],mc_p)[0]
                rows.append(dict(distance=d,side=side,heading=heading,order_A=a,order_B=b,
                                 priority=q,accuracy=p,steps=t,on_time=on_time,delivered=delivered,
                                 mc_correct=int(np.sum(choices==order[q])),mc_steps=mc_t))
            cell_header = dict(epsilon=eps,release_count=W,arm=arm)
            cells.extend(dict(**cell_header,**r) for r in rows)
            summary = {k:float(np.mean([r[k] for r in rows])) for k in ("accuracy","steps","on_time","delivered","mc_steps")}
            summary["mc_accuracy"] = sum(r["mc_correct"] for r in rows)/(len(rows)*draws)
            # Allow ample Monte Carlo tolerance; the exact finite-design estimates are primary.
            assert abs(summary["accuracy"]-summary["mc_accuracy"]) < .005
            assert summary["delivered"] == 1. and abs(summary["steps"]-summary["mc_steps"]) < .15
            summaries.append(dict(**cell_header,**summary))
    write_rows(HERE/"development_grid.csv",grid)
    write_rows(HERE/"results.csv",summaries)
    write_rows(HERE/"cells.csv",cells)
    receipt = dict(simulator="RWARE 2.0.0",development_trajectories=len(dev),test_trajectories=len(test),
                   test_factor_cells=len(groups),steps_endpoint="actual requested-shelf delivery",
                   noise_draws_per_cell=draws, code_and_evidence_sha256={p.name:file_digest(p) for p in
                   (HERE/"design.json",HERE/"run.py",HERE/"results.csv",HERE/"cells.csv",HERE/"development_grid.csv",
                    HERE/"simulator_trajectories.csv",ENV/"run_probe.py",SRC/"icra_privacy/privacy.py")})
    (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2))
    for row in summaries:
        if row["epsilon"] == D["primary_epsilon"]:
            print(row)


if __name__=="__main__":
    main()
