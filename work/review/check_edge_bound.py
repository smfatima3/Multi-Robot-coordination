"""Deterministic analytical check for live uniform-weight V8 edges (no simulated data).
Usage: python check_edge_bound.py /path/to/icra_paper1_experiments
"""
import argparse, json, math, re
from pathlib import Path
from scipy.special import betainc, betaln
from scipy.integrate import quad
import yaml

def bound(root):
    cfg = yaml.safe_load((root / "configs/base.yaml").read_text())
    front = yaml.safe_load((root / "configs/phase_b.yaml").read_text())
    m, priv, env = cfg["model"], cfg["privacy"], cfg["environment"]
    d, tau = m["embedding_dim"], m["alignment_threshold"]
    weights = list(m["alignment_weights"].values())
    if len(weights) != 3 or any(abs(w-1/3)>1e-12 for w in weights):
        raise ValueError("Derivation is for three equal, positive alignment weights.")
    c = 3*tau-2
    if not (d >= 2 and 0 < c < tau < 1): raise ValueError("outside theorem domain")
    match = re.search(r"-(\d+)ag-", env["id"])
    if not match: raise ValueError("Read fleet size from the registered environment")
    n = int(match.group(1))
    H,W = env["max_steps"],priv["window_releases"]
    if H != W: raise ValueError("different release horizon")
    if min(m["message_clip_norms"].values())<=0: raise ValueError("nonpositive clipping radius")
    lg=math.log(1/priv["delta"])
    R=max((e/(math.sqrt(lg+e)+math.sqrt(lg)))**2/W for e in front["epsilon_window_values"])
    def cap(x):
        v=0.5*betainc((d-1)/2,0.5,1-x*x)
        v2=quad(lambda t:math.exp(-betaln(.5,(d-1)/2))*(1-t*t)**((d-3)/2),x,1,epsabs=1e-25)[0]
        if not math.isclose(v,v2,rel_tol=1e-9):raise ArithmeticError("beta/integration mismatch")
        return float(v)
    u,v=cap(tau),cap(c)
    q=min(1.,3*u*v*v)
    pair=math.exp(R/2)*math.sqrt(q)
    return dict(d=d,tau=tau,robots=n,H=H,max_R=R,cap_tau=u,cap_min_cos=v,
                reference_pair_bound=q,private_pair_bound=pair,
                episode_any_edge_bound=min(1.,H*math.comb(n,2)*pair))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("package",type=Path)
    print(json.dumps(bound(parser.parse_args().package),indent=2))
