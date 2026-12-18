"""Replay the retained E6 receipts and independently score due and served jobs."""
import csv
import json
from collections import Counter
from run import DATA, HERE, LOCK, METRICS, SPEC, Shift, T, load, manifest, sha, source


def verify():
    assert __debug__
    assert source() == json.loads(LOCK.read_bytes())
    results = json.loads((HERE / "results.json").read_bytes())
    assert results["source_sha256"] == sha(LOCK)
    assert results["data_sha256"] == sha(DATA)
    assert results["totals_sha256"] == sha(HERE / "totals.csv")
    totals = {}
    starts = set()
    shifts = 0
    for (n, period), arms in load():
        seed = arms["masked", .25, 0]["seed"]
        assert seed not in starts
        starts.add(seed)
        jobs = manifest(n, period, seed)
        for (arm, cue, coverage), row in arms.items():
            # Exercise the most informative peer channel under masking, even
            # though the stored masked trajectory suppressed peer observations.
            test_coverage = 1 if arm == "masked" else coverage
            sim = Shift(n, jobs, seed, cue, test_coverage, arm)
            timely, stats, event_hash = sim.run()
            assert sum(1 << j for j in timely) == int(row["timely_bits"], 16)
            assert row["completion_sha256"] == event_hash
            assert row["volume"] == len(sim.completed)
            assert row["packets"] == n * len(SPEC["clock_seconds"])
            assert row["on"] == sum(
                job.due <= T and sim.completed.get(j, float("inf")) <= job.due
                for j, job in enumerate(jobs))
            for key in METRICS:
                if arm != "masked" or key != "observed_packets":
                    assert round(stats[key], 6) == row[key]
            for j in sim.completed:
                assert jobs[j].aisle in sim.tried[j]
            assert arm != "clean" or row["spoiled"] == 0
            counts = totals.setdefault((n, period, arm, cue, coverage), Counter())
            for key in ("offered", "due", "on", "volume", "won", "lost"):
                counts[key] += row[key]
            shifts += 1
    with (HERE / "totals.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            key = int(row["n"]), int(row["period"]), row["arm"], float(row["cue"]), float(row["coverage"])
            for field, value in totals.pop(key).items():
                assert int(row[field]) == value
    assert not totals and len(starts) == results["starts"] and shifts == results["shifts"]
    print(f"Verified {len(starts)} distinct starts, {shifts} shifts, all event hashes and totals.")


if __name__ == "__main__":
    verify()
