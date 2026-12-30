# E13 · When does a private report help a warehouse fleet meet deadlines?

[Interactive paired replays](https://smfatima3.github.io/Multi-Robot-coordination/#priority) · [Native tables](tables.md) · [Graph study](graph/README.md) · [Figure PDF](effects.pdf) · [Design](plan.md) · [Code and data checks](#reproduce-the-native-results)

A robot keeps its most recent successful local reading. If it lacks one, it can use a nonblank private packet from a peer with an opportunity to observe the item. Otherwise, it falls back to the earlier inventory record. **This rule improved on-time service most for orders without a local read whose assigned peer had a viewing opportunity.** The receiver can identify this group before opening the packet. The comparison measures the effect of changing the fleet policy, including interactions between orders.

![Effect on deadlines with and without a local observation](effects.svg)

## Main result

In two new RAWSim-O configurations, 768 matched 20-robot starts produced 15,360 scored requests per policy. Keeping the local observation and using eligible private reports otherwise met 12,242 station deadlines, versus 12,025 with reports masked. The difference was **+217 timely picks, or +1.41 percentage points [0.80, 2.04]**. We observed 1,030 gains and 813 losses. Every offered order stayed in the denominator.

| Predefined group or outcome | RAWSim-O · two new layouts | Adapted Lay2Graph-MAPD · fresh demand |
|---|---:|---:|
| Peer opportunity without a local read | +5.63 [3.96, 7.31] | +5.11 [4.46, 5.73] |
| Successful local read | −0.78 [−1.86, 0.28] | −0.37 [−1.50, 0.74] |
| Peer effect minus local effect | +6.41 [4.29, 8.47] | +5.47 [4.20, 6.72] |
| Completions per robot by the horizon | +0.0021 [−0.0008, 0.0051] | +0.0119 [0.0073, 0.0165] |

The first three rows use percentage points. Each column passed its four criteria, with nominal simultaneous 95% intervals within that study and support on both layouts. We applied the locked rules to unrounded estimates. A negative effect as large as 1.86 points remains compatible with the native local data. Equivalence depends on the prespecified ±2-point margin. The native volume interval is compatible with zero. The volume test required a lower limit above −0.10 items per robot, equivalent to two of the 20 items in a wave.

The native clock measures a station item pick by 120 s after release and counts picks through 150 s. The graph clock measures sink arrival by 55 s and counts arrivals through 100 s. On the two *previously used* graph footprints, 2,560 matched starts gave 23,056 timely arrivals versus 21,749 under masking, a gain of 1,307 across 51,200 requests. We report the graph experiment separately. Neither endpoint directly measures customer shipment or continuous shift throughput.

## Mechanism and controls

* **Access to a report.** With no local read and an assigned peer opportunity, 3,294 of 4,013 orders met the native deadline with local priority versus 3,069 with masking. The other groups contributed −31 local and +23 remaining deadlines. Across all orders, the policy corrected 991 first choices and spoiled 297. Orders with a changed first choice contributed 354 deadline gains and 125 losses. Orders with unchanged first choices contributed 676 gains and 688 losses. This decomposition is descriptive because a change in choice is observed after the intervention.
* **Interference.** Every one of the 3,958 local orders kept the same first choice under masking and local priority. Still, 136 gained and 167 lost a deadline as other robots changed their plans. The local margin limits the average net effect on this group. It cannot guarantee protection of each order or establish that clean peer information would be worthless to every carrier with a read.
* **Preventing overrides.** The original receiver used the same private packets but could replace a successful local observation. Of 193 conflicting choices, retaining the local read was correct 176 times and wrong 17 times. Local priority added 57 timely picks overall versus that original rule (+0.37 points [0.08, 0.68]) and 46 among locally informed orders (+1.16 points [0.44, 1.91]). The larger +217 comparison includes access to messages. The graph comparison with the original receiver yielded only 29 additional timely arrivals in 51,200 requests.
* **Sender assignment.** Holding local priority fixed, the native effect versus a fixed cyclic peer was +1.30 points [0.68, 1.92]. The estimate versus a greedy recency rule was +0.23 points [−0.04, 0.50]. Superiority to recency remains unresolved on both platforms. A clean report control gained 2.77 points [2.32, 3.24] over masking in the native study, a descriptive pointwise interval.

The four primary tests use Bonferroni-adjusted percentile intervals from 20,000 complete-start bootstrap resamples, paired across arms and stratified by layout. Each layout contributes equally to the effect. Raw counts pool requests. The all-order masking contrast and four private comparisons use a separate simultaneous family of five. Secondary graph intervals are pointwise. These intervals describe variation in starts conditional on each pair of layouts.

## What a warehouse team can use

Before dispatch, record whether the carrier has a successful read and whether its assigned peer could have seen the candidate address. Replay matched demand with a site-specific service cutoff. Track the deadlines gained and lost in each group, including unchanged destinations. Compare a simple recency assignment under the same receiver before adopting a more complicated matcher. Calibrate the acceptable loss, scan error, stock changes and cutoff from site data. A fixed dispatch wave in simulation cannot establish an operational return on investment.

## Design and scope

The [E12 audit](../e12/override_audit/) suggested local priority after the original study. E13 is a fresh test. We locked the [design](plan.md), [generator hashes](protocol.json) and sample size locally before scoring. This was an internal protocol lock without third-party registration. A Windows worker import conflict was corrected before any scored record was saved. The scorer and independent checks implement the written analysis separately. Earlier pilots, preflight warm-ups and audit replays contribute no orders to these estimates.

The [inherited simulator instrument](../e12/plan.md) uses a 150 s common warm-up followed by a single wave with fixed releases. It models side-facing sensors on recorded paths, assumes a 10% miss probability per continuous viewing opportunity and allows a simulated stock change for 40% of orders. An explicit positive or negative panel read identifies one of two disjoint candidates. The warehouse reserves the correct pod. A wrong first choice creates a physical detour followed by correct recovery. Assignment favors carriers with prior geometric exposure for half the orders. These assumptions, the two new geometries and the simulated panel readings limit transfer to real fleets. No camera or physical robot was evaluated.

Every private sender transmits once on a public schedule using ternary randomized response with ε = 2, including blanks. Local priority changes the receiver only. It saves no transmissions or privacy budget. The guarantee covers the reported symbol conditional on public inputs. The simulator logs unperturbed truth and coordinates for research. Visible behavior can reveal information beyond the packet.

## Reproduce the native results

From the repository root, use Python 3.13.3, NumPy 2.3.0 and SciPy 1.15.3. Figure rendering used Matplotlib 3.11.1. Preserve LF line endings and enable assertions. The following checks run locally from the archived records.

```sh
python -B work/rss_extension/e13/check.py
python -B work/rss_extension/e13/score.py --verify
python -B work/rss_extension/e13/interval_check.py
python -B work/rss_extension/e13/report.py --site --verify
python -B work/rss_extension/e13/figure.py
```

The independent check verified all 107,520 native policy decisions, clocks and first-choice vectors. The interval check reconstructed all ten estimates and intervals from integer event counts. The frozen source and upstream checksums are in [protocol.json](protocol.json). The compressed record digest appears in [results.json](results.json). For the [other 358,400 decisions](graph/checks.json), follow the [graph commands](graph/README.md#reproduction).

For simulation, use a fresh scratch directory and .NET 10. Only Windows x64 without a system SDK needs the optional first command below. The build fetches the pinned [RAWSim-O revision](https://github.com/merschformann/RAWSim-O/tree/3f056ba7ea418c119afcc315cd5d476a66a7a396) and applies the same instrumentation as E12, with two additional geometries. We used the Windows runtime 10.0.16. The replay command checks complete records for two starts on each layout. All four matched exactly.

```sh
# Optional Windows runtime setup
python -B work/rss_extension/raw/prepare_windows.py scratch13
python -B work/rss_extension/e13/build.py scratch13
python -B work/rss_extension/e13/native.py scratch13 lock
python -B work/rss_extension/e13/native.py scratch13 replay
# Full regeneration in a working copy
python -B work/rss_extension/e13/native.py scratch13 run --workers 3
python -B work/rss_extension/e13/score.py
python -B work/rss_extension/e13/report.py --site
```

The 768 warm-ups generated 2,153 distinct closed-loop simulations. Identical decision vectors within a start reuse the same simulation. The [compressed archive](paired.jsonl.gz) contains one JSON object per start with [E12 field definitions](../e12/README.md#archive-fields). It retains position samples for masked and local-priority runs only. The seven arms are masked, priority, route (original), recent, fixed, clean and old_recent. See [native tables](tables.md) for all counts. The four project-page illustrations are the first qualifying gains and losses in archive order for peer decisions that changed correctness and for local orders whose choices stayed fixed. They were selected after scoring to explain the mechanism.
