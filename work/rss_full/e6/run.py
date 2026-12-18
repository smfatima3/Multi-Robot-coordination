"""Run locked E6 starts serially and aggregate matched outcomes."""
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import os
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from fleet import HERE, SPEC, Shift, T, manifest


LOCK = HERE / "design_lock.json"
DATA = HERE / "paired.csv.gz"
METRICS = ["on", "volume", "packets", "observed_packets", "addressed", "choices", "changed",
           "corrected", "spoiled", "picked", "misses", "lane_wait_s", "station_wait_s",
           "lane_waits", "station_waits"]
FIELDS = ["n", "period", "seed", "arm", "cue", "coverage", "offered", "due", *METRICS,
          "won", "lost", "timely_bits", "completion_sha256"]
PRIMARY = ["weak_full_pp", "weak_minus_reliable_pp", "full_minus_limited_pp", "volume_per_robot"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source():
    return {name: sha(HERE / name) for name in ("protocol.json", "fleet.py", "run.py", "checks.py")}


def strata():
    for n in SPEC["fleet_sizes"]:
        for period in SPEC["arrival_period_seconds"]:
            yield n, period


def starts():
    for k, (n, period) in enumerate(strata()):
        for replicate in range(SPEC["starts_per_stratum"]):
            yield n, period, SPEC["seed_base"] + k * 10000 + replicate


def conditions():
    for cue in SPEC["local_cue_accuracy"]:
        yield "masked", cue, 0
        for coverage in SPEC["coverage"]:
            for arm in ("clean", "private"):
                yield arm, cue, coverage


def paired(n, period, seed):
    jobs = manifest(n, period, seed)
    due = sum(job.due <= T for job in jobs)
    reference = {}
    for arm, cue, coverage in conditions():
        shift = Shift(n, jobs, seed, cue, coverage, arm)
        timely, stats, fingerprint = shift.run()
        if arm == "masked":
            reference[cue] = timely
        baseline = reference[cue]
        bits = hex(sum(1 << j for j in timely))
        row = [n, period, seed, arm, cue, coverage, len(jobs), due]
        row.extend(round(stats[key], 6) for key in METRICS)
        row.extend([len(timely - baseline), len(baseline - timely), bits, fingerprint])
        yield dict(zip(FIELDS, row, strict=True))


def collect():
    # A complete seed is one recoverable checkpoint. Atomic replace protects restarts.
    folder = HERE / "blocks"
    folder.mkdir(exist_ok=True)
    for index, (n, period, seed) in enumerate(starts(), 1):
        path = folder / f"{seed}.gz"
        if not path.exists():
            text = io.StringIO(newline="")
            csv.DictWriter(text, FIELDS, lineterminator="\n").writerows(paired(n, period, seed))
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))
            tmp.replace(path)
        if index % 32 == 0:
            print(f"Completed {index} matched starts", flush=True)
    tmp = DATA.with_suffix(".tmp")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as output:
        output.write((",".join(FIELDS) + "\n").encode())
        for _, _, seed in starts():
            output.write(gzip.decompress((folder / f"{seed}.gz").read_bytes()))
    tmp.replace(DATA)


def load():
    with gzip.open(DATA, "rt", encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream)
        for n, period, seed in starts():
            jobs = manifest(n, period, seed)
            due_ids = sum(1 << j for j, job in enumerate(jobs) if job.due <= T)
            groups = {}
            for arm, cue, coverage in conditions():
                row = next(rows)
                for key in FIELDS:
                    if key in ("cue", "coverage", "lane_wait_s", "station_wait_s"):
                        row[key] = float(row[key])
                    elif key not in ("arm", "timely_bits", "completion_sha256"):
                        row[key] = int(row[key])
                assert (row["n"], row["period"], row["seed"]) == (n, period, seed)
                assert (row["arm"], row["cue"], row["coverage"]) == (arm, cue, coverage)
                assert row["offered"] == len(jobs) and row["due"] == due_ids.bit_count()
                assert row["on"] <= row["volume"] <= row["picked"] <= len(jobs)
                timely = int(row["timely_bits"], 16)
                assert timely & ~due_ids == 0 and timely.bit_count() == row["on"]
                groups[arm, cue, coverage] = row
                baseline = int(groups["masked", cue, 0]["timely_bits"], 16)
                assert row["won"] == (timely & ~baseline).bit_count()
                assert row["lost"] == (baseline & ~timely).bit_count()
            yield (n, period), groups
        assert next(rows, None) is None


def contrast(group):
    def benefit(cue, coverage, metric):
        return group["private", cue, coverage][metric] - group["masked", cue, 0][metric]
    weak = benefit(.25, 1, "on")
    return [weak, weak - benefit(.8, 1, "on"), weak - benefit(.25, .25, "on"),
            benefit(.25, 1, "volume"), group["masked", .25, 0]["due"]]


def effects(sums, n):
    point = sums[..., :4].astype(float)
    point[..., :3] *= 100 / sums[..., 4, None]
    point[..., 3] /= n * SPEC["starts_per_stratum"]
    return point


def analyze():
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    data = {key: [] for key in strata()}
    totals = {}
    for key, group in load():
        data[key].append(contrast(group))
        for condition, row in group.items():
            total = totals.setdefault((*key, *condition), Counter())
            for field in ["offered", "due", *METRICS, "won", "lost"]:
                total[field] += row[field]
    summary = []
    for (n, period, arm, cue, coverage), counts in totals.items():
        base = totals[n, period, "masked", cue, 0]
        assert counts["due"] == base["due"]
        summary.append(dict(n=n, period=period, arm=arm, cue=cue, coverage=coverage, **counts,
                            on_time_percent=100 * counts["on"] / counts["due"],
                            benefit_pp=100 * (counts["on"] - base["on"]) / counts["due"]))
    with (HERE / "totals.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    centers, draws = {}, []
    for (n, period), block in data.items():
        size = len(block)
        assert size == SPEC["starts_per_stratum"]
        values = np.array(block)
        centers[f"{n}/{period}"] = effects(values.sum(axis=0), n).tolist()
        weights = rng.multinomial(size, np.full(size, 1 / size), size=SPEC["bootstrap_draws"])
        draws.append(effects(weights @ values, n))
    level = .05 / (2 * len(PRIMARY))
    bounds = np.quantile(np.mean(draws, axis=0), [level, 1-level], axis=0)
    means = np.mean(list(centers.values()), axis=0)
    results = {}
    for i, name in enumerate(PRIMARY):
        margin = -.1 if name == "volume_per_robot" else 0
        results[name] = dict(mean=means[i], lo=bounds[0, i], hi=bounds[1, i],
                             passed=bool(bounds[0, i] > margin))
    report = dict(primary=results, joint_pass=all(row["passed"] for row in results.values()),
                  strata_order=PRIMARY, strata=centers, starts=sum(map(len, data.values())),
                  shifts=sum(map(len, data.values())) * len(list(conditions())),
                  source_sha256=sha(LOCK), data_sha256=sha(DATA), totals_sha256=sha(HERE / "totals.csv"),
                  python=sys.version.split()[0], numpy=np.__version__)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        with LOCK.open("x", encoding="utf8") as stream:
            json.dump(source(), stream, sort_keys=True, indent=2)
    elif sys.argv[1:] in (["run"], ["analyze"]):
        assert __debug__ and source() == json.loads(LOCK.read_bytes())
        if sys.argv[1] == "run":
            collect()
        analyze()
    else:
        raise SystemExit("python run.py freeze | run | analyze")
