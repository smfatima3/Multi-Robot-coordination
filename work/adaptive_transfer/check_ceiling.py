"""Analytic four-robot control for changing only allocation; audit the saved paired traces."""
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import quad
from scipy.special import betaln, gammaln, hyp2f1, ndtr, ndtri


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V8 = ROOT / "work/v8/icra_paper1_experiments"
sys.path.insert(0, str(V8 / "src"))
from icra_privacy.env import make_rware_env
from icra_privacy.privacy import per_release_rho_from_window_epsilon


def central_bound(d, tau):
    a = (d - 3) / 2
    threshold = 3 * (1 - tau)
    assert a > 0 and 0 < threshold < 2
    k = 3 * (a + 1)
    log_base = (-3*betaln(0.5,a+1) + 3*a*math.log(2) + k*math.log(threshold)
                + 3*gammaln(a+1) - gammaln(k + 1))
    factor = hyp2f1(k, -3*a, k+1, threshold / 6)
    integral = quad(lambda u: k*u**(k-1)*(1-threshold*u/6)**(3*a),0,1,
                    epsabs=1e-14)[0]
    assert math.isclose(factor,integral,rel_tol=3e-12)
    return math.exp(log_base)*integral


def ceilings(epsilon, delta, horizon, pair_count, goals, q):
    rho = per_release_rho_from_window_epsilon(epsilon,delta,horizon)
    cut = ndtri(q/2)
    pair = ndtr(cut+math.sqrt(rho)) + ndtr(cut-math.sqrt(rho))
    coupling = 2*pair_count*pair
    return dict(rho_per_release=rho,one_pair_step=pair,episode_one_arm=horizon*pair_count*pair,
                paired_action_divergence_probability=horizon*coupling,
                absolute_mean_delivery_difference=goals*coupling*horizon*(horizon+1)/2)


def audit_saved(path, configs):
    goals, horizon, pairs = configs
    acc = dict(episodes=0,private_links=0,pair_opportunities=0,
               changed_steps=0,changed_deliveries=0,requested_shelves=0)
    with zipfile.ZipFile(path) as z:
        for seed in range(6201,6209):
            prefix = f"e1/full/{seed}/evaluation/"
            meta = json.loads(z.read(prefix+"verified.json"))
            assert meta["accountant"]["epsilon_window"] == 20
            assert meta["accountant"]["window_releases"] == horizon
            traces = {}
            states = []
            for arm in ("private_live","private_masked"):
                raw = z.read(prefix + arm + ".npz")
                episode_meta = json.loads(z.read(prefix + arm + ".json"))
                assert hashlib.sha256(raw).hexdigest() == episode_meta["trace_sha256"]
                states.append([e["initial_state_sha256"] for e in episode_meta["episodes"]])
                with np.load(io.BytesIO(raw),allow_pickle=False) as trace:
                    traces[arm] = {k:trace[k] for k in ("live_graph","action","deliveries","episode_ids")}
            assert states[0] == states[1]
            live, mask = traces.values()
            assert np.array_equal(live["episode_ids"],mask["episode_ids"])
            assert live["live_graph"].shape == (horizon,32,pairs)
            assert np.all(live["deliveries"] <= goals)
            acc["episodes"] += len(live["episode_ids"])
            acc["private_links"] += int(live["live_graph"].sum())
            acc["pair_opportunities"] += live["live_graph"].size
            acc["changed_steps"] += int(np.any(live["action"]!=mask["action"],axis=-1).sum())
            acc["changed_deliveries"] += int(np.count_nonzero(live["deliveries"]!=mask["deliveries"]))
            acc["requested_shelves"] += int(live["deliveries"].sum())
    return acc


def main():
    cfg = yaml.safe_load((V8/"configs/base.yaml").read_text())
    phase = yaml.safe_load((V8/"configs/phase_b.yaml").read_text())
    model, priv, env_cfg = cfg["model"], cfg["privacy"], cfg["environment"]
    assert all(math.isclose(w,1/3) for w in model["alignment_weights"].values())
    assert len(model["alignment_weights"]) == 3 and model["group_feature_layer"] == "individual"
    assert env_cfg["msg_bits"] == 0 and env_cfg["id"] == "rware-small-4ag-v2"
    env = make_rware_env(cfg,seed=730910)
    try:
        goals = len(env.unwrapped.goals)
        pairs = math.comb(env.unwrapped.n_agents,2)
    finally:
        env.close()
    horizon = priv["window_releases"]
    assert goals == 2 and pairs == 6 and horizon == env_cfg["max_steps"] == 500
    q = central_bound(model["embedding_dim"],model["alignment_threshold"])
    estimates = {str(e):ceilings(e,priv["delta"],horizon,pairs,goals,q) for e in phase["epsilon_window_values"]}
    evidence = ROOT / "outputs/RSS_Modal_full_evidence.zip"
    saved = audit_saved(evidence,(goals,horizon,pairs))
    assert saved["changed_steps"] == saved["changed_deliveries"] == saved["private_links"] == 0
    source_files = [evidence, V8/"configs/base.yaml",V8/"configs/phase_b.yaml",
                    V8/"src/icra_privacy/model.py",V8/"src/icra_privacy/privacy.py",Path(__file__)]
    report = dict(reference_central_probability_upper=q, by_episode_epsilon=estimates,
                  observed_uniform_private_vs_masked=saved,goals=goals, unordered_robot_pairs=pairs,
                  sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    (HERE/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
