# Can a robot’s past route predict whether its report will help?

**Development check and proposed experiment.** The proximity and file checks below are complete. See [E12 results](e12/tables.md) for the subsequent service test and [the external graph check](e12/graph/README.md). The E10 and E11 results use the original synthetic coverage conditions.

## Which benchmark supports the test?

* [Lay2Graph-MAPD, EUMAS 2026](https://doi.org/10.1007/978-3-032-39395-1_30) generates intralogistics routing graphs and supports task assignment and path planning. The [benchmark record](https://doi.org/10.5281/zenodo.20159708) describes the public inputs. We inspected the [pinned repository examples](https://github.com/juknierim/Lay2Graph-MAPD-Framework/tree/f04d860374ab636ddd6199c5643e3b78b5f5505b/ScenarioEvaluationServices/scenario_evaluation/evaluation_mapd) directly. The standard and bottleneck 35 × 21 grids have 2,540 and 1,640 nodes. In the two selected cases all 20 starts and 200 pickup and delivery pairs per case resolved on their graphs. The inputs give the source explicitly and allow 86,400 seconds from release to deadline for every order checked. Keep the originals as controls. Publish any two-address uncertainty and service cutoff transformation as a benchmark adaptation. A graph needs a new planner integration or a validated geometry conversion to run with RAWSim-O.
* [RAWSim-O](https://github.com/merschformann/RAWSim-O) already provides the native movement, station events and aisle generator used here. This is the simplest way to test a new observation model on local CPUs. [RWARE](https://github.com/semitable/robotic-warehouse) also exposes nearby requested shelves and custom maps, which permits an independent grid-level check. A requested shelf flag is a simplified observation.
* [Chaffilla et al. (2025)](https://doi.org/10.3390/drones9110792) describe warehouse image acquisition with pose, time and shelf references. This motivates what to log. A [2026 analysis of mobile RFID observations](https://www.mdpi.com/2813-2203/5/2/19) uses [real robot tag reads](https://doi.org/10.5281/zenodo.1215660) across five library inventory runs. Those data can probe the sensitivity of a radio model to missed reads. They do not validate a warehouse camera or order service. Use sensing assumptions appropriate to the hardware.

## What the local CPU pilot established

The [pilot](raw/coverage_pilot.py) ran 16 separate development starts on the familiar 8 × 6 aisle layout. Eight used 20 robots and eight used 50. The first wave followed masked operation. Before the second wave at 150 seconds, we measured the distance from each unladen robot to either of the two candidate locations for each of 560 requests. These locations remain stationary through the first wave. All observations are one-second samples strictly before release. Distances are between centers. The calculation uses neither item identity nor deadline outcomes. A single sample inside the radius counts as an opportunity. The same starts were replayed to check the original counts before adding a one-to-one sender limit.

| Lookback | Radius | Carrier | Assigned peer | Any peer | Peer only | Distinct senders for peer-only orders |
|---|---:|---:|---:|---:|---:|---:|
| 30 s | 0.4 m | 1 | 3 | 43 | 43 | 36 |
| 30 s | 1.2 m | 6 | 6 | 177 | 174 | 122 |
| 150 s | 0.4 m | 24 | 24 | 457 | 434 | 395 |
| 150 s | 1.2 m | 102 | 107 | 553 | 451 | 447 |

Counts refer to requests. The original assigned peer is the next robot by ID. The last column uses maximum bipartite matching, excluding carriers with their own opportunity, self reports and repeated senders. Each peer can supply at most one order. At 1.2 m over 30 seconds, matching covered 31/160 requests in the smaller fleet and 91/400 in the larger one. The pooled fraction is 122/560. Proximity alone cannot determine a successful read. These figures omit occlusion, heading, sensor failures, dwell and communication delay. The two radii are exploratory. No delivery effects are estimated here.

## Proposed held-out test

1. **Freeze geometry and decision rules.** Use the existing RAWSim-O layout for development only. Validate new aisle counts, cross-aisle placement and station arrangements with technical checks before running service comparisons. Hold out complete layouts and seeds, with no tuning on their outcomes. Use additional Lay2Graph-MAPD instances for a distinct external check after validating the mapping. Report results per layout. The two examples above are development inputs.
2. **Collect observations before selecting a sender.** Begin with a shared warm-up carrying unrelated orders. At each timestamp, record all readable pod identifiers from actual simulated positions. For an optical model, require calibrated range, orientation to a visible face, a clear ray, enough exposure time and a successful read. Record the observed inventory version at that time. Apply latency, missed reads and changes of contents before dispatch. Keep old observations stale. Absence of a read must never imply the other address is correct. Do not look up current truth to repair an old record.
3. **Predict before opening a report.** Use publicly known address candidates, route histories and timing to select a one-to-one matching without consulting scan outcomes. Freeze an age cutoff on development data. Predict a useful effect when only a matched peer recently passed within view and little gain when the carrier has a fresh reliable record. Classify every order from the common history, including those with no contact. Prevent information leakage through sender choice, timing or payload length. For later waves with divergent motion, estimate whole-policy effects over all assigned starts separately.
4. **Run paired policies.** Use the same initial inventory, congestion, order stream, receiver and queue rules. Compare masked, clean and private observations, a fixed peer, a simple last-seen rule and the stale inventory record. Add a perfect warehouse record as a ceiling. Hold packet slots and sender caps fixed across private comparisons, including randomized blanks. Ensure the decision code cannot read the reserved pod or a true pickup target. Matched trajectories may diverge after delivery of the report. Include all missing reports and missed deadlines.
5. **Define a decision before running.** Proposed margins to lock before testing are +2 percentage points for the useful group, ±2 points for the negligible group and a maximum loss of 0.1 items served per robot. Require the simultaneous interval to exceed the gain threshold, lie inside the negligible interval and exclude the volume loss, respectively. Also report the interaction, unconditional fleet effect, and the fraction with a usable observation. Resample paired starts within each held-out layout, show per-layout uncertainty and choose sample size from development variance and eligibility. Do not infer generalization across arbitrary layouts from two maps.
6. **Audit the mechanism.** Log sensor eligibility, actual read, packet age, release, first stop, recovery distance, time spent waiting and service. Preserve the distinction between station service and shipment. Repeat the observer audit because public paths can reveal the inventory location independently of packet privacy.

## Reproduce the two development checks

From the project root, follow the [build instructions](raw/README.md) to prepare a disposable scratch directory. The input check only requires Python and network access. It streams six files into memory. It records checksums without redistributing third-party data.

```sh
python -B work/rss_extension/scan_layouts.py
python -B work/rss_extension/raw/coverage_pilot.py scratch
```

[Input checksums](scan_layouts.json) · [Per-start proximity counts](raw/coverage_pilot.json)
