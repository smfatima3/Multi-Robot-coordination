# E12 · Can a robot anticipate the value of a peer's report?

[Main results and intervals](tables.md) · [Interactive order explorer](https://smfatima3.github.io/Multi-Robot-coordination/#trajectory) · [Locked protocol](plan.md) · [External check](graph/README.md) · [Earlier proximity pilot](../paths.md)

### Findings

The native study met three of four prespecified criteria. In 1,246 orders with a peer opportunity and no local read, private reports gained **6.63 percentage points [4.01, 9.26]**. For 1,256 orders with local reads, the effect was **−0.73 [−2.77, 1.30]**. The difference was **7.36 points [3.89, 10.93]**. The volume margin passed. The interval for local reads crossed the −2 point boundary, so the precondition for a camera experiment was not met. The design does not establish equivalence or prove harm.

Across 4,480 orders, matched private access met 3,627 deadlines and masking met 3,564. Of the paired outcomes, 337 improved and 274 worsened. The extra 63 timely orders comprise +82 in the peer group, −9 in the local group and −10 among the remaining 1,978 requests. The primary rates weight the two layouts equally, whereas these counts are pooled. The difference from a greedy recency rule was −0.04 points [−0.38, 0.29], a pointwise interval. No superiority over that simple baseline was established.

Only 472 local-read orders also had a matched peer opportunity. For those orders the descriptive private effect was −2.76 points [−5.67, 0.06]. A reliable local observation may be displaced when the receiver follows an eligible packet. The weak result in the full local group deserves further testing. The external graph study also found a positive peer effect and an inconclusive local equivalence test. These results support a conditional claim about service in simulation.

![Deadline effects and simultaneous intervals in both simulation studies](effects.svg)

### Why local observations were overridden

The [follow-up audit and counterfactual replays](override_audit/README.md) found 57 conflicts between a local scan and an eligible private packet, including 52 that displaced a correct local choice. Giving the local scan priority produced 17 additional timely station services and 15 additional timely sink arrivals in the two studies. These exploratory comparisons use the same starts. The original equivalence test remains inconclusive.

### Question

Can a receiver anticipate the deadline benefit of a report from its own information and the sender’s past route? The primary study uses adapted RAWSim-O v1.0.14. It tests **station item service within 120 seconds**. An external sensitivity analysis uses public Lay2Graph-MAPD inputs, another controller and **arrival at a sink within 55 seconds**. The clocks, observation processes and endpoints differ. The results are reported separately.

### From route to decision

1. Twenty robots carry out a common warm-up with unrelated orders. The simulator checks sensor geometry at half-second intervals. Eligible readings require range, viewing angle, consecutive visibility and an unobstructed view of a labeled face. Robot bodies and racks can block the view. Each continuous view can fail. The sensor is an analytical model with assumed parameters. There are no camera images in this study.
2. For each upcoming request, two candidate racks may hold the item. A versioned record at a rack confirms presence or explicit absence, while a failed read leaves uncertainty. A snapshot from before the warm-up can disagree with the current inventory. We retain the latest successful record with a two-second lag. Record changes occur in the observation model. The native warehouse reserves the actual release-time pod.
3. A public matching assigns carriers, preferring recent views for a random half of the work. It retains every proposed order. A second matching assigns peers, prioritizing requests without a carrier opportunity. No inventory or successful read is used to assign senders. The receiver classifies each order before opening a report. “Peer” means no successful local scan and a matched peer opportunity. “Local” means a successful local scan, which may have gone stale. “None” means neither source was available. “Both” is the subset with a local scan and peer opportunity.
4. One ternary randomized response per sender at release uses ε = 2. Blank and nonblank observations use the same mechanism. The conditional bound covers the transmitted observation symbol given the public context. Movement, geometry, warehouse records and the research archive fall outside this guarantee. The pseudorandom generators support simulation reproducibility. They are unsuitable for deployment as sources of secret randomness.
5. A nonblank eligible packet overrides the local scan or older inventory record. If the first visit is wrong, an extra unladen trip is needed to verify the other location. Native routing and shared station queues continue until 300 s. The intervention acts across the fleet. Individual changed visits do not identify a single-robot causal effect.

| Policy | Receiver input |
|---|---|
| masked | Personal scan if present, otherwise the older warehouse record |
| route | Private report from the matched peer, subject to public opportunity |
| clean | Same matching and sensor, without packet randomization |
| fixed | Private report from the next carrier ID cyclically |
| recent | Private report after greedy newest-first assignment |
| stale | Older warehouse record alone |
| perfect | True release-time record as an information control |
| accept | Route assignment with private nonblanks accepted even when no view was possible |

The perfect-information controller can still experience congestion. The nominally clean transmitter can send a stale or missing scan. A single change of inventory within the version-history model is an assumption. The receiver does not see inventory truth, except in the explicit perfect-record control. All compared carriers are selected by the same public assignment. This is a controlled test of verification under uncertainty, with no evidence here about blind warehouse management, field perception or a trained communication model.

### Reproduction

Use Python 3.13.3, NumPy 2.3.0 and SciPy 1.15.3. Keep Python assertions enabled. From the repository root, run the analysis from the saved archives without the native simulator.

```sh
python -m pip install numpy==2.3.0 scipy==1.15.3
python -B work/rss_extension/e12/test_policy.py
python -B work/rss_extension/e12/score.py size
python -B work/rss_extension/e12/score.py
python -B work/rss_extension/e12/audit.py
python -B work/rss_extension/e12/independent.py
python -B work/rss_extension/e12/report.py
python -B work/rss_extension/e12/figure.py
python -B work/rss_extension/e12/examples.py docs/assets/paths12.json
```

Use the [external reproduction commands](graph/README.md) to regenerate the graph experiment. The independent checker compares all eight primary point estimates and simultaneous intervals across the two analyses. The input design and sample-size calculation for the native study are in [plan.md](plan.md) and [size.json](size.json). We inspected 18 [development starts](development.jsonl.gz) first. The two additional geometry probes stopped before the scored wave, so neither entered the trial. Both protocols were recorded locally before the corresponding outcomes were examined. No external preregistration is claimed.

For native simulation use a fresh scratch directory. Use the first line only on Windows x64 without a .NET 10 SDK. The builder reuses the pinned RAWSim-O sources and verified upstream checksum from E10. The runner can resume completed per-start blocks. A fresh scratch directory forces simulation even with a committed archive. The command checks equality of decoded records before accepting a rerun.

```sh
python -B work/rss_extension/raw/prepare_windows.py scratch12
python -B work/rss_extension/e12/build.py scratch12
python -B work/rss_extension/e12/runner.py scratch12 replay
python -B work/rss_extension/e12/runner.py scratch12 dev --size 18
python -B work/rss_extension/e12/runner.py scratch12 run --workers 3
```

When both panels are readable at the same instant they indicate the same address. The log keeps the first panel’s presence bit. The independent audit checks that agreement explicitly.\n\nThe replay checks the complete saved events, positions and sensor observations on the first two test starts of each new layout. The runner also compares the hash of all pre-release robot histories against the warm-up within each start. It rejects collisions and inconsistent event orderings. No GPU, training run, proprietary model, or external compute service is required.

### Archive fields

One line per start in [paired.jsonl.gz](paired.jsonl.gz). See [input hashes](protocol.json), [analysis](results.json) and [event checks](audit.json). The 20 rows in each policy share order indices. The simulation stores positions in centimeters, event times in seconds since warm-up start, and sensor timestamps in half-second ticks. Missing event or symbol values are −1. The change time −1000 means no version change.

* `visible` stores time, observer ID, order index and candidate index for every qualified exposure. The deterministic sensor draw can be reconstructed using the seed. `counts` records passing range, side view, incidence, unobstructed ray and two-sample tests, respectively.
* `meta` stores carrier, old record, inventory change time, local opportunity time, read time, local value, group (0 none, 1 peer, 2 local) and last local panel presence bit.
* `radio` contains sender, opportunity time, read time, scan value before noise, randomized packet and last panel presence bit, one set per assignment.
* `jobs` contains order ID, carrier ID, two candidate IDs, truth, first choice, release, due time, dispatch, successful pickup, item service, order closure, station ID, attempts, first visit, station arrival and centimeters traveled after the first visit through pickup.
* `xy` records each robot’s planar coordinates at release and every five seconds through 100 s after release. `distance` records full fleet travel including warm-up, in centimeters. `coords` lists candidate ID and position in order, two per request.

Only the two named new aisle configurations support the native comparison. The adapted graph check uses different resolutions and orders on the two known graph footprints. The number of independent warehouse layouts is small even though each run has many orders.
