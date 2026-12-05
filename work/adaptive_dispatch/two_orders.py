"""Compose independent, event-verified warehouse routes for two concurrent customer orders."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from run import D, HERE, accuracy, file_digest, per_release_rho_from_window_epsilon, write_rows


PROTOCOL = json.loads((HERE / "two_orders_design.json").read_text())


def outcomes():
    rows = {}
    with (HERE / "simulator_trajectories.csv").open() as file:
        for r in csv.DictReader(file):
            key = int(r["distance"]),int(r["scout_side"]),r["heading"],int(r["request"]),int(r["first_target"])
            assert key not in rows and r["delivered"] == "1"
            rows[key] = int(r["delivery_time"]),int(r["on_time"])
    assert len(rows) == 96
    return rows


def paired_paths(table, distances):
    stations = list(itertools.product(distances,D["scout_sides"],D["courier_headings"],(0,1)))
    # Rows enumerate every ordered pair of distinct physical station instances. Their layouts may match.
    members = list(itertools.product(stations,repeat=2))
    paths = {}
    for correct_A,correct_B in itertools.product((0,1),repeat=2):
        indices = []
        for A,B in members:
            a = table[(*A, A[-1] if correct_A else 1-A[-1])]
            b = table[(*B, B[-1] if correct_B else 1-B[-1])]
            indices.append([a[0], b[0], max(a[0],b[0]), a[1]*b[1]])
        paths[correct_A,correct_B] = np.asarray(indices,dtype=float).mean(axis=0)
    return paths,len(members)


def expected(paths, by_priority):
    result = np.zeros(4)
    for urgent in (0,1):
        p = by_priority[urgent]
        for outcome,values in paths.items():
            prob = np.prod([pi if c else 1-pi for pi,c in zip(p,outcome,strict=True)])
            result += .5*prob*values[[urgent,1-urgent,2,3]]
    return result


def ranks(p1,p2):
    return [(p1,p2),(p2,p1)]


def check_permutation_equivalence(rho, high):
    """Couple the independent noises by rank and verify identical decoded actions sample by sample."""
    rng = np.random.default_rng(887177)
    by_rank = rng.normal(size=(8192,2))
    checks = 0
    for bits in itertools.product((-1,1),repeat=2):
        for urgent in (0,1):
            perm = [urgent,1-urgent]
            rank_sigma = np.sqrt(2/(rho*np.array([high,1-high])))
            identity_noise = by_rank[:,perm]
            direct = np.asarray(bits) + rank_sigma[perm]*identity_noise
            ranked = np.asarray(bits)[perm] + rank_sigma*by_rank
            assert np.array_equal(direct,ranked[:,perm])
            checks += len(direct)
    return checks


def main():
    table = outcomes()
    dev,n_dev = paired_paths(table,D["development_distances"])
    test,n_test = paired_paths(table,D["evaluation_distances"])
    h = D["matched_fraction"]
    rows = []
    grid = []
    sample_checks = 0
    for eps,W in itertools.product(D["epsilon_values"],PROTOCOL["release_counts"]):
        rho = per_release_rho_from_window_epsilon(eps,PROTOCOL["delta"],W)
        sample_checks += check_permutation_equivalence(rho,h)
        g = lambda f: accuracy(f,rho)
        def named(f):
            return [(g(f),g(1-f))]*2
        def weighted(v,w):
            return float(w*v[0]+(1-w)*v[1])
        w = PROTOCOL["primary_urgent_weight"]
        candidates = [(weighted(expected(dev,named(f)),w),f) for f in D["fixed_development_grid"]]
        best = min(candidates)[1]
        assert best == 0.5
        grid.extend(dict(epsilon=eps,release_count=W,fraction_A=f,weighted_steps=cost) for cost,f in candidates)
        arms = {"best_fixed_customer":named(best),"adaptive_customer":ranks(g(h),g(1-h)),
                "fixed_priority_slots":ranks(g(h),g(1-h)),"urgent_only":ranks(g(1),.5),
                "clean":ranks(1.,1.),"masked":ranks(.5,.5)}
        for name,armspec in arms.items():
            result = expected(test,armspec)
            for weight in PROTOCOL["sensitivity_urgent_weights"]:
                rows.append(dict(epsilon=eps,release_count=W,arm=name,urgent_weight=weight,
                                 weighted_steps=weighted(result,weight),urgent_steps=result[0],
                                 ordinary_steps=result[1],unweighted_steps=weighted(result,.5),
                                 both_finished_steps=result[2],both_on_time=result[3],both_delivered=1.))
    write_rows(HERE/"two_order_results.csv",rows)
    write_rows(HERE/"two_order_dev.csv",grid)
    artifacts = [HERE/name for name in ("two_orders_design.json","two_orders.py","two_order_results.csv",
                                        "two_order_dev.csv","simulator_trajectories.csv")]
    record = dict(design_cells_per_split=2*n_test,dev_cells=2*n_dev,physical_test_paths=48,
                  physical_dev_paths=48,rank_equivalence_noise_vectors=sample_checks,
                  sha256={p.name:file_digest(p) for p in artifacts})
    (HERE/"two_order_receipt.json").write_text(json.dumps(record,indent=2))
    print(record)
    for r in rows:
        if r["epsilon"]==20 and r["urgent_weight"]==.75:
            print(r)


if __name__ == "__main__":
    main()
