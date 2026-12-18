# E6 — When a peer’s aisle report changes a deadline

In this guided-aisle simulation, private reports helped most when carriers had a weak local cue and passing peers could read all eligible labels. The mean improvement was **0.796 percentage points** across four fleet and demand settings. All four prespecified interval criteria passed. The effect size describes this simulated operating model.

## Design

Each of 384 starts generated one workload for ten matched 500-second shifts. Each combination of 20 or 50 robots and 80- or 120-second interarrival periods per robot had 96 starts. We varied the probability that a local cue identified the correct aisle (25% or 80%) independently of label readability (25% or 100%). One masked shift per cue level served as the control for both readability levels. The other shifts used clean or private reports.

Robots serve their own queues in arrival order. They reserve shared lane segments and picking stations. Travel includes acceleration, braking and turns. A wrong choice requires recirculation and a new attempt. A passing robot can observe its designated peer’s first unpicked order only when scanning the relevant aisle and the label is readable. Even at 100% readability, a peer may never encounter the label. Each sender transmits five times. Private messages use randomized response over four aisle IDs and a blank, with ε = 4 per packet. A report identifying an untried aisle overrides the local cue at the next choice.

## Results

The table reports private minus masked effects. The reference condition uses 25% cue accuracy and 100% readability. The two comparisons of benefits subtract the indicated condition’s private-minus-masked effect from the reference effect.

| Prespecified contrast | Estimate | Simultaneous 95% interval |
|---|---:|---:|
| On-time service in the reference condition | +0.796 pp | [+0.606, +0.984] |
| Difference in benefits versus 80% cue accuracy | +0.691 pp | [+0.478, +0.903] |
| Difference in benefits versus 25% readability | +0.591 pp | [+0.441, +0.744] |
| Completions per robot per shift in the reference condition | +0.0497 | [+0.0436, +0.0557] |

The service denominator includes every request due by 500 seconds, including unserved requests. Volume includes all completions by 500 seconds. Within each fleet and arrival setting we pooled on-time and due counts, then weighted the four settings equally. Intervals use 10,000 paired bootstrap draws within settings and Bonferroni adjustment across four contrasts. The three service intervals had to exceed zero. The volume lower bound had to exceed −0.1 completion per robot.

| Robots | Interarrival period | Due orders | Masked on time | Private on time | Difference |
|---:|---:|---:|---:|---:|---:|
| 20 | 120 s | 6,639 | 5,574 | 5,594 | +0.30 pp |
| 20 | 80 s | 9,961 | 7,795 | 7,878 | +0.83 pp |
| 50 | 120 s | 16,626 | 6,872 | 7,103 | +1.39 pp |
| 50 | 80 s | 24,911 | 3,714 | 3,878 | +0.66 pp |

These descriptive counts use the reference condition. Pooling all 58,137 due orders would give larger fleets more weight than the prespecified analysis.

## Scope

E6 tests the information mechanism in a custom event-driven model. Its carrier cue, four-aisle search policy, station-level service endpoint and timing differ from the RWARE studies. It provides no direct test of the fitted RWARE receiver, an external simulator or a physical fleet. The model assumes fixed assignments, designated peers, exclusive lane segments, off-lane waiting space and instantaneous broadcasts. It omits detailed collision geometry, finite-buffer spillback, radio delays and site-calibrated parameters. The nominal sender bound of ε = 20 per shift covers randomized packet contents conditional on public inputs. Order identities, traffic patterns and visible motion can reveal additional information.

## Reproduction

From the repository root, use Python 3.13.3 and NumPy 2.3.0. Preserve the original file bytes because the design lock and result hashes include line endings. Run the checks and replay first.

```sh
python -B work/rss_full/e6/checks.py
python -B work/rss_full/e6/verify.py
```

The replay checks all 3,840 shift completion hashes, service counts and selected totals against the archived data. It also changes peer readability in the masked condition to test invariance. To regenerate the tables and intervals from the compact receipts, run `python -B work/rss_full/e6/run.py analyze`. To regenerate trajectories, use `python -B work/rss_full/e6/run.py run` in a fresh copy without a `blocks` directory. The latter command reuses any existing checkpoint blocks and rewrites the receipts and summaries.

[Protocol](protocol.json) · [Design lock](design_lock.json) · [Paired receipts](paired.csv.gz) · [All conditions](totals.csv) · [Estimates and hashes](results.json)
