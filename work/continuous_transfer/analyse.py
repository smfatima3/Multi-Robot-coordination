"""Validate native events and estimate paired delivery effects for the locked warehouse study."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent.parent / "outputs"
DRAWS = 50_000
BOOT_SEED = 720941
MARGIN = 1.0
PRIMARY = ("private_known", "private_need")
ARRAYS = ("actions", "events", "rewards", "replacements", "signal", "initial_queue", "final_queue")
LABELS = {
    "masked": "Masked",
    "private_known": "Private, local lead",
    "private_need": "Private, no local lead",
    "clean_known": "Clean, local lead",
    "clean_need": "Clean, no local lead",
    "private_all": "Private, both classes",
    "clean_all": "Clean, both classes",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_episode(path, layout, seed, arm):
    with np.load(path, allow_pickle=False) as saved:
        row = json.loads(saved["row"].item())
        assert (row["layout_name"], row["seed"], row["arm"]) == (layout, seed, arm), path
        arrays = {key: saved[key] for key in ARRAYS}
        for key, array in arrays.items():
            expected = row.get(key + "_sha256", row.get("hashes", {}).get(key))
            assert expected == sha(array.tobytes()), (path, key)
        signals = arrays["signal"]
        keys = saved["signal_keys"].tolist()
        assert len(keys) == len(set(keys)) and signals.shape == (5, 4, len(keys)), path
        sig = dict(zip(keys, np.moveaxis(signals, -1, 0)))
    actions, events, rewards, repl = (arrays[k] for k in ARRAYS[:4])
    assert actions.shape == (500, 4) and rewards.shape == (500, 4) and events.shape == (500,), path
    assert np.array_equal(rewards, np.repeat(events[:, None], 4, axis=1)), path
    assert repl.ndim == 2 and repl.shape[1] == 4, path
    assert np.all((repl[:, 0] >= 0) & (repl[:, 0] < 500)), path
    assert np.all((repl[:, 1] >= 0) & (repl[:, 1] < 4)), path
    assert np.all(repl[:, 2] != repl[:, 3]) and np.all(np.diff(repl[:, 0]) >= 0), path
    assert np.array_equal(np.bincount(repl[:, 0].astype(int), minlength=500), events), path
    for slot in range(4):
        sequence = repl[repl[:, 1] == slot]
        assert np.array_equal(sequence[:-1, 3], sequence[1:, 2]), path
    assert len(repl) == int(events.sum()) == row["deliveries"], path
    queue = arrays["initial_queue"].tolist()
    assert len(queue) == len(set(queue)) == 4, path
    for _, slot, old, new in repl:
        assert queue[slot] == old and new not in queue, path
        queue[slot] = int(new)
    assert queue == arrays["final_queue"].tolist(), path
    assert np.all(np.isin(sig["class"], (0, 1, 2))), path
    assert np.all(sig["local_true"] <= sig["local_count"]), path
    assert np.all(sig["received"] >= 0) and np.all(sig["clean_opportunity"] >= 0), path
    assert np.all(sig["received_true"] <= sig["received"]), path
    assert np.all(sig["clean_available_true"] <= sig["clean_opportunity"]), path
    assert np.array_equal(sig["target_changed"], sig["actual_target"] != sig["shadow_target"]), path
    assert np.array_equal(sig["action_changed"], sig["actual_action"] != sig["shadow_action"]), path
    assert np.array_equal(sig["actual_action"], actions[::100]), path
    allowed = {
        "masked": (), "private_known": (1,), "private_need": (2,), "clean_known": (1,),
        "clean_need": (2,), "private_all": (1, 2), "clean_all": (1, 2),
    }[arm]
    assert np.all(sig["received"][~np.isin(sig["class"], allowed)] == 0), path
    silent = sig["received"] == 0
    assert not np.any(sig["target_changed"][silent]) and not np.any(sig["action_changed"][silent]), path
    return row, sig


def summarize_signals(episodes):
    result = {}
    for cls, label in enumerate(("ineligible", "known", "need")):
        counts = dict(decisions=0, starts_eligible=0, starts_receiving=0, starts_clean_opportunity=0,
                      starts_target_changed=0, clean_available_true=0, received_true=0,
                      target_corrected=0, target_reversed=0, with_actionable_clean_opportunity=0,
                      local_count=0, local_true=0, opportunities=0, received=0, target_changed=0,
                      action_changed=0, with_clean_opportunity=0, with_report=0)
        for sig in episodes:
            take = sig["class"] == cls
            counts["decisions"] += int(take.sum())
            counts["starts_eligible"] += int(take.any())
            counts["starts_receiving"] += int(np.any(take & (sig["received"] > 0)))
            counts["starts_clean_opportunity"] += int(np.any(take & (sig["clean_opportunity"] > 0)))
            counts["starts_target_changed"] += int(np.any(take & (sig["target_changed"] > 0)))
            counts["with_clean_opportunity"] += int(np.count_nonzero(sig["clean_opportunity"][take]))
            counts["with_report"] += int(np.count_nonzero(sig["received"][take]))
            counts["with_actionable_clean_opportunity"] += int(np.count_nonzero(sig["clean_available_true"][take]))
            counts["target_corrected"] += int(np.count_nonzero(take & (sig["actual_target_true"] > sig["shadow_target_true"])))
            counts["target_reversed"] += int(np.count_nonzero(take & (sig["actual_target_true"] < sig["shadow_target_true"])))
            for key in ("local_count", "local_true", "received", "target_changed", "action_changed",
                        "received_true", "clean_available_true"):
                counts[key] += int(sig[key][take].sum())
            counts["opportunities"] += int(sig["clean_opportunity"][take].sum())
        result[label] = counts
    return result


def analyze():
    spec = json.loads((HERE / "protocol.json").read_bytes())
    layouts, arms, n = list(spec["layouts"]), spec["arms"], spec["seeds_per_layout"]
    assert len(layouts) == 2 and n == 64 and set(arms) == set(LABELS)
    matrices, mechanisms, inventory = {}, {}, {}
    source_keys, layout_hashes = set(), {}
    pretreatment = ("class", "local_count", "local_true", "clean_opportunity", "clean_code", "private_code", "catalog_size")
    for layout in layouts:
        cells = {arm: [] for arm in arms}
        layout_digests = set()
        totals = np.empty((n, len(arms)), dtype=int)
        first = spec["layouts"][layout]["first_seed"]
        for index, seed in enumerate(range(first, first + n)):
            initial, start_sig = None, None
            for j, arm in enumerate(arms):
                path = HERE / "runs" / "heldout" / layout / f"{seed}-{arm}.npz"
                row, sig = load_episode(path, layout, seed, arm)
                if initial is None:
                    initial = row["initial"]
                    start_sig = sig
                assert initial == row["initial"], path
                for key in pretreatment:
                    assert np.array_equal(start_sig[key][0], sig[key][0]), (path, key)
                source_keys.add(row["source_key"])
                layout_digests.add(row["layout_sha"])
                inventory[path.relative_to(HERE).as_posix()] = sha(path.read_bytes())
                totals[index, j] = row["deliveries"]
                cells[arm].append(sig)
        assert len(layout_digests) == 1
        layout_hashes[layout] = layout_digests.pop()
        matrices[layout] = totals
        mechanisms[layout] = {arm: summarize_signals(cells[arm]) for arm in arms}
    assert len(source_keys) == 1 and len(set(layout_hashes.values())) == 2
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    means = np.zeros((DRAWS, len(arms)))
    for matrix in matrices.values():
        # A single set of indices per layout applies to all arms in each draw.
        for offset in range(0, DRAWS, 1000):
            indices = rng.integers(n, size=(min(1000, DRAWS - offset), n))
            means[offset:offset + len(indices)] += matrix[indices].mean(axis=1) / len(layouts)
    combined = np.vstack(list(matrices.values()))

    def contrast(a, b, coverage):
        i, j = arms.index(a), arms.index(b)
        alpha = (1 - coverage) / 2
        lower, upper = np.quantile(means[:, i] - means[:, j], [alpha, 1 - alpha], method="linear")
        delta = combined[:, i] - combined[:, j]
        return dict(mean=float(delta.mean()), lower=float(lower), upper=float(upper), coverage=coverage,
                    improved=int((delta > 0).sum()), tied=int((delta == 0).sum()), worsened=int((delta < 0).sum()),
                    layout_means={name: float((v[:, i] - v[:, j]).mean()) for name, v in matrices.items()})

    primary = {a: contrast(a, "masked", .975) for a in PRIMARY}
    known, need = [primary[a] for a in PRIMARY]
    gates = dict(known_equivalent=bool(known["lower"] > -MARGIN and known["upper"] < MARGIN),
                 need_benefits=bool(need["lower"] > MARGIN))
    gates["both_delivery_predictions"] = all(gates.values())
    mechanisms_ok = {}
    for cls in ("known", "need"):
        rows = [mechanisms[k]["private_" + cls][cls] for k in layouts]
        mechanisms_ok[cls + "_minimum_exposure"] = all(c["starts_receiving"] >= 32 for c in rows)
        mechanisms_ok[cls + "_decision_changed"] = any(c["target_changed"] or c["action_changed"] for c in rows)
    gates["mechanism_checks"] = all(mechanisms_ok.values())
    gates["full_transfer_supported"] = gates["both_delivery_predictions"] and gates["mechanism_checks"]
    secondary = {a + "-masked": contrast(a, "masked", .95) for a in arms if a != "masked"}
    for a, b in (("private_need", "private_known"), ("clean_need", "clean_known"),
                 ("private_known", "clean_known"), ("private_need", "clean_need"), ("private_all", "clean_all")):
        secondary[a + "-" + b] = contrast(a, b, .95)
    counts = {arm: {name: int(matrix[:, j].sum()) for name, matrix in matrices.items()} for j, arm in enumerate(arms)}
    return dict(protocol_sha256=sha((HERE / "protocol.json").read_bytes()), analysis_sha256=sha(Path(__file__).read_bytes()),
                source_key=source_keys.pop(), layout_sha256=layout_hashes, n_per_layout=n, arms=arms,
                margin=MARGIN, bootstrap_draws=DRAWS, bootstrap_seed=BOOT_SEED,
                counts=counts, primary=primary, delivery_gates=gates, mechanism_checks=mechanisms_ok,
                secondary=secondary, mechanism=mechanisms,
                inventory_sha256=inventory, paired_deliveries={k: v.tolist() for k, v in matrices.items()})


def fmt(x):
    return f"{x['mean']:+.3f} [{x['lower']:+.3f}, {x['upper']:+.3f}]"


def render(data):
    counts, primary = data["counts"], data["primary"]
    n = data["n_per_layout"]
    layouts = list(data["layout_sha256"])
    total_n = n * len(layouts)
    lines = [
        "Continuous warehouse transfer | frozen 500-step delivery evaluation", "",
        f"{n} independent starts per map, {total_n} matched starts, {len(data['inventory_sha256'])} complete episodes.",
        "Each delivery is a native request replacement, cross-checked against all four native global rewards.",
        "The primary intervals use equal map weights and paired episode resampling within each map.",
        "Two 97.5% percentile intervals give nominal simultaneous 95% coverage by Bonferroni.",
        f"The prespecified meaningful difference was {MARGIN:g} delivery per 500-step episode.", "",
        "Arm | " + " | ".join(layouts) + " | pooled total | per episode | difference vs masked [interval]",
    ]
    table = [r"% Complete deliveries in 500 RWARE steps. Rows share the same initial states.",
             r"\begin{tabular}{lrrrr}", r"\hline",
             "Receiver policy & " + " & ".join(layout.title() for layout in layouts) + r" & Mean & Paired difference \\", r"\hline"]
    for arm in data["arms"]:
        by_map = counts[arm]
        total = sum(by_map.values())
        interval = primary.get(arm, data["secondary"].get(arm + "-masked"))
        formatted = fmt(interval) if interval else "reference"
        fields = [LABELS[arm], *map(str, by_map.values()), str(total), f"{total / total_n:.3f}", formatted]
        lines.append(" | ".join(fields))
        tex = [LABELS[arm], *map(str, by_map.values()), f"{total / total_n:.2f}", formatted if interval else "---"]
        table.append(" & ".join(tex) + r" \\")
    table.extend([r"\hline", r"\end{tabular}",
                  r"% Map columns give total deliveries; the mean and contrasts are per episode.",
                  r"% Private class-specific contrasts use simultaneous 95\% intervals; other contrasts use pointwise 95\%."])
    lines += ["", f"Local-lead equivalence criterion met: {data['delivery_gates']['known_equivalent']}.",
              f"No-local-lead superiority criterion met: {data['delivery_gates']['need_benefits']}.",
              f"Both delivery predictions supported: {data['delivery_gates']['both_delivery_predictions']}.",
              f"Exposure and decision-change criteria met: {data['delivery_gates']['mechanism_checks']}.",
              f"Full registered transfer claim supported: {data['delivery_gates']['full_transfer_supported']}.", "",
              "Secondary contrasts, pointwise 95% paired intervals (exploratory)."]
    for name, result in data["secondary"].items():
        lines.append(f"{name}  {fmt(result)}")
    lines += ["", "At each scheduled receiver decision, 'need' means an eligible robot without a recent direct owned-rack lead.",
              "A clean opportunity is an actual nonblank addressed rack selected by a peer on the same realized trajectory.",
              "Target and action changes compare the factual decision against withholding this slot's report in the same state.",
              "Each row below is map-specific. Starts may contribute decisions in both classes.",
              "Map / policy / class | eligible starts | starts receiving | classified decisions | with clean opportunity | with report | changed targets | changed actions | true local leads / recorded leads"]
    for name, by_arm in data["mechanism"].items():
        for arm in data["arms"]:
            classes = ("known",) if arm.endswith("known") else ("need",) if arm.endswith("need") else ("known", "need")
            for label in classes:
                cell = by_arm[arm][label]
                line = [f"{name} / {arm} / {label}"]
                line += [str(cell[key]) for key in ("starts_eligible", "starts_receiving", "decisions",
                         "with_clean_opportunity", "with_report", "target_changed", "action_changed")]
                line.append(f"{cell['local_true']} / {cell['local_count']}")
                lines.append(" | ".join(line))
    lines += ["", "Classes are pre-message at each release. Earlier interventions can change later poses and classes.",
              "Causal delivery comparisons use whole policies on matched starts. Mechanism counts describe their realized trajectories.",
              f"Protocol SHA-256 {data['protocol_sha256']}", f"Episode source key {data['source_key']}"]
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "RSS_continuous_transfer_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUTS / "RSS_continuous_transfer_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    assert __debug__
    result = analyze()
    render(result)
    (HERE / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
