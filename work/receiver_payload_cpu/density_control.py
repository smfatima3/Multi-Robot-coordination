"""Matched-mask payload permutation for the two-bay, W=500 dispatch diagnostic."""
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml

import run as base


def csv_rows(name):
    with (base.HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def outcomes(keys):
    table = {}
    for r in csv_rows("simulator_trajectories.csv"):
        key = (int(r["distance"]), int(r["scout_side"]), r["heading"], int(r["request"]), int(r["first_target"]))
        assert key not in table and int(r["delivered"]) == 1
        assert int(r["delivery_time"]) == int(r["restricted_time"]) == len(r["actions"].split())
        table[key] = (int(r["delivery_time"]), int(r["on_time"]))
    assert len(table) == 2 * len(keys)
    arr = np.array([[table[(*k, initial)] for initial in (0, 1)] for k in keys])
    return arr[:, :, 0], arr[:, :, 1]


def block_rows(model, cfg, clipped, decoder, keys, outcomes_by_target, seed, block):
    draws = base.SPEC["draws_per_block"]
    n = len(keys)
    g = torch.Generator().manual_seed(base.SPEC["random_seed"] + seed * 1000 + block)
    noises = {k: torch.randn(draws, n // 2, 2, 32, generator=g).repeat_interleave(2, dim=1).reshape(-1, 2, 32)
              for k in base.LAYER_NAMES}
    rho = base.per_release_rho_from_window_epsilon(base.SPEC["eps"], base.SPEC["delta"], 500)
    msg = model.privatize_messages({k: x.repeat(draws, 1, 1) for k, x in clipped.items()},
                                   noises, torch.full((draws * n, 3), 1/3), rho, True)
    weights = torch.tensor([cfg["model"]["alignment_weights"][k] for k in base.LAYER_NAMES])
    score, _ = model.alignment(msg, weights)
    alignment = score[:, 0, 1].view(draws, n)
    a, c = decoder["global"]
    target = (((msg["global"][:, 1].view(draws, n, 32).double() - c) * a).sum(-1) > 0)
    swap_index = torch.arange(n) ^ 1
    assert all(k[:-1] == keys[i ^ 1][:-1] and k[-1] != keys[i ^ 1][-1] for i, k in enumerate(keys))
    assert torch.equal(a, a[swap_index]) and torch.equal(c, c[swap_index])
    truth = np.array([k[-1] for k in keys])
    rows = []
    for gate, active in (("threshold_zero", alignment > 0), ("open", torch.ones_like(alignment, dtype=torch.bool))):
        honest = (target & active).sum(0).double()
        permuted = ((target[:, swap_index] & active).sum(0) + honest) / 2
        # Both branches reuse the same mask, including any information carried by admission.
        for channel, counts in (("truthful", honest), ("permuted", permuted)):
            metrics = base.expected((counts / draws).numpy(), truth, *outcomes_by_target)
            rows.append(dict(seed=seed, block=block, gate=gate, channel=channel, accepted=int(active.sum()),
                             opportunities=active.numel(), **metrics))
    return rows


@torch.inference_mode()
def main():
    assert __debug__
    torch.set_num_threads(1)
    dev, x_dev = base.states(base.SPEC["development_distances"])
    keys, x_test = base.states(base.SPEC["evaluation_distances"])
    assert set(dev).isdisjoint(keys)
    times = outcomes(keys)
    frozen = json.loads((base.HERE / "results.json").read_text())
    bundles = [(base.ROOT / "outputs/RSS_Modal_full_evidence.zip", "expected_checkpoint_bundle_sha256"),
               (base.ROOT / "work/modal_job/inputs/ICRA_experimentation_v8.zip", "expected_v8_zip_sha256")]
    for p, design_key in bundles:
        assert base.sha(p.read_bytes()) == base.SPEC[design_key]
    with zipfile.ZipFile(bundles[1][0]) as src:
        for p in (base.SRC / "icra_privacy").glob("*.py"):
            assert p.read_bytes() == src.read("icra_paper1_experiments/src/icra_privacy/" + p.name)
    open_exact = {int(r["seed"]): r for r in csv_rows("open_exact.csv") if r["payload"] == "global" and int(r["W"]) == 500}
    blocks, means = [], []
    with zipfile.ZipFile(bundles[0][0]) as z:
        for seed in base.SPEC["checkpoints"]:
            prefix = f"e1/full/{seed}/"
            weights = z.read(prefix + "train/checkpoint.pt")
            config = z.read(prefix + "train/config.yaml")
            identity = json.loads(z.read(prefix + "checkpoint_identity.json"))
            assert base.sha(weights) == identity["checkpoint_sha256"] == frozen["checkpoint_hashes"][str(seed)]
            assert base.sha(config) == identity["config_sha256"]
            cfg = yaml.safe_load(config)
            loaded = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
            meta = loaded["extra"]
            model = base.HierarchicalActorCritic(meta["context_dims"], meta["n_actions"], cfg).eval()
            model.load_state_dict(loaded["model_state"], strict=True)
            layer = lambda x: model.clipped_messages(model.encode_clean(x))
            decoder = base.templates(dev, layer(x_dev), keys)
            clipped = layer(x_test)
            data = []
            for b in range(base.SPEC["blocks"]):
                data.extend(block_rows(model, cfg, clipped, decoder, keys, times, seed, b))
            blocks.extend(data)
            for gate in ("threshold_zero", "open"):
                for channel in ("truthful", "permuted"):
                    rows = [r for r in data if (r["gate"], r["channel"]) == (gate, channel)]
                    metrics = {k: np.mean([r[k] for r in rows]) for k in ("steps", "accuracy", "on_time")}
                    mc = dict(metrics)
                    if gate == "open" and channel == "truthful":
                        metrics = {k: float(open_exact[seed][k]) for k in metrics}
                        assert abs(mc["steps"] - metrics["steps"]) < .1
                    if gate == "open" and channel == "permuted":
                        assert mc["steps"] == 30 and mc["accuracy"] == .5
                    means.append(dict(seed=seed, gate=gate, channel=channel, accepted=sum(r["accepted"] for r in rows),
                                      opportunities=sum(r["opportunities"] for r in rows), **metrics, mc_steps=mc["steps"]))
            print(f"Matched masks scored for checkpoint {seed}", flush=True)
    summaries = []
    deltas = []
    for gate in ("threshold_zero", "open"):
        for channel in ("truthful", "permuted"):
            arm = [r for r in means if (r["gate"], r["channel"]) == (gate, channel)]
            summaries.append(dict(gate=gate, channel=channel, accepted=sum(r["accepted"] for r in arm),
                                  opportunities=sum(r["opportunities"] for r in arm),
                                  **{k: float(np.mean([r[k] for r in arm])) for k in ("steps", "accuracy", "on_time")}))
        assert summaries[-1]["accepted"] == summaries[-2]["accepted"]
        effects = []
        for seed in base.SPEC["checkpoints"]:
            pair = {r["channel"]: r for r in means if r["seed"] == seed and r["gate"] == gate}
            assert pair["permuted"]["accepted"] == pair["truthful"]["accepted"]
            effects.append(pair["permuted"]["steps"] - pair["truthful"]["steps"])
        mc = []
        for b in range(base.SPEC["blocks"]):
            arm = [r for r in blocks if r["block"] == b and r["gate"] == gate]
            mc.append(sum((1 if r["channel"] == "permuted" else -1) * r["steps"] for r in arm) / len(base.SPEC["checkpoints"]))
        deltas.append(dict(gate=gate, truthful_steps_saved=float(np.mean(effects)), seed_effects=effects,
                           descriptive_checkpoint_t95=base.interval(effects), paired_MC_mean=float(np.mean(mc)),
                           conditional_MC_t95=base.interval(mc)))
    base.csv_out("density_blocks.csv", blocks)
    base.csv_out("density_checkpoints.csv", means)
    report = dict(method="Post hoc W=500 sensitivity check. A fixed strict weighted alignment score >0 or an open "
                  "gate admits observations. Both channels keep the true binary admission decision for every noise draw "
                  "and state. Exact averaging over the identity and swap permutations within each pair of opposite-request "
                  "twins holds geometry, scout side, heading and coupled mechanism noise fixed while removing payload-order "
                  "association before conditioning on admission. This preserves any residual information conveyed by "
                  "the admission decision. Silent fallback is left. Single global shelf-summary payload. The truthful "
                  "open result uses the previously saved analytic Gaussian integral. Eight frozen checkpoints, 24 states, "
                  "48 saved reward-confirmed deterministic trajectories, 4096 noise draws per state and checkpoint. "
                  "Checkpoint t intervals are descriptive. Monte Carlo intervals condition on these fixed states and "
                  "checkpoints; neither interval estimates generalization to other environments.",
                  arms=summaries, contrasts=deltas, checkpoint_hashes=frozen["checkpoint_hashes"],
                  command="work/rware_env/Scripts/python work/receiver_payload_cpu/density_control.py",
                  hashes={p.name: base.sha(p.read_bytes()) for p in (Path(__file__), base.HERE/"run.py",
                          base.HERE/"protocol.json", base.HERE/"open_exact.csv", base.HERE/"simulator_trajectories.csv")})
    (base.HERE / "density_results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
