# External check on Lay2Graph-MAPD

[Protocol](plan.md) · [Input hashes and source lock](protocol.json) · [All estimates](results.json) · [Paired records](paired.jsonl.gz) · [Technical checks](checks.json) · [Development records](development.jsonl.gz) · [Known-address controls](original.json)

The [Lay2Graph-MAPD framework](https://doi.org/10.1007/978-3-032-39395-1_30) and [benchmark record](https://doi.org/10.5281/zenodo.20159708) provide public logistics inputs. We used [the authors’ repository at a fixed revision](https://github.com/juknierim/Lay2Graph-MAPD-Framework/tree/f04d860374ab636ddd6199c5643e3b78b5f5505b/ScenarioEvaluationServices/scenario_evaluation/evaluation_mapd). Our test changes the routing controller, inventory uncertainty, releases and deadlines. These scores apply to that adaptation. The original source IDs remain in separate controls.

### Results

The 1 m grids cover the same two footprints as the development grids. We used 256 fresh simulation starts per footprint. Each start includes 20 requests, eight policies and shifted inventory histories. Each policy saw all 10,240 requests. The primary comparison here is private access with route matching versus masking, both with the same personal observations. We scored reaching the assigned sink by 55 s. Reusing identical choice vectors required 2,683 distinct policy rollouts, excluding development, controls and replays.

| Graph | Group | Orders | Timely masked | Timely private | Newly timely | Newly late |
|---|---|---:|---:|---:|---:|---:|
| Standard | Peer | 2,822 | 1,664 | 1,881 | 396 | 179 |
| Standard | Local | 303 | 258 | 246 | 6 | 18 |
| Standard | All | 5,120 | 3,139 | 3,332 | | |
| Bottleneck | Peer | 2,298 | 565 | 629 | 161 | 97 |
| Bottleneck | Local | 288 | 122 | 120 | 10 | 12 |
| Bottleneck | All | 5,120 | 1,276 | 1,333 | | |

| Contrast, equal graph weights | Estimate | 95% interval |
|---|---:|---:|
| Peer, percentage points | +5.24 | [3.82, 6.66] |
| Local, percentage points | −2.33 | [−5.24, 0.57] |
| Peer minus local, percentage points | +7.56 | [4.24, 10.87] |
| Served by 100 s per carrier | +0.0139 | [0.0042, 0.0234] |

The four intervals above are simultaneous within this adaptation. The positive peer result and interaction are consistent with a difference in communication value by information state. The local interval extends outside the proposed ±2-point margin. In particular, a recent local read can be more accurate than a private observation that overrides it. Only 591 requests had local reads, of which 217 also had a matched peer opportunity.

Across all orders, private access met 4,665 deadlines against 4,415 under masking (+2.44 points, pointwise 95% interval [1.79, 3.09]). Its gain over a fixed peer was 2.20 points [1.54, 2.84]. The comparison with simple recency weighting was +0.11 [−0.13, 0.35]. Clean access improved on masking by 4.52 [3.82, 5.22]. These contrasts are exploratory.

### Limits and checks

The 1 m graphs have 635 and 410 nodes. We interpret adjacent grid links as bidirectional, use unit-speed point robots and prohibit simultaneous occupancy or head-on swaps. The controller can stall and has no completeness guarantee. In separate known-source controls with 500 published orders each, 496 and 216 finished within 1,800 s. The other requests were unfinished when observation stopped, still inside the original 24-hour deadlines. Both 200-order development controls finished all requests. The two resolution settings also change the order sets. The intervention uses sampled source and sink pairs with an added second source and a common release. This tests sensitivity to layout and routing assumptions. It cannot validate performance in a physical warehouse.

The observer knows both candidate addresses and the carrier. Its 60 s motion accuracy with private reports was 78.98% on the standard graph and 67.78% on the bottleneck graph. The corresponding packet-only accuracies were 65.16% and 62.50%. The motion observer uses later information. Motion lies outside the packet guarantee.

The archive contains rows indexed by area and simulation seed, including sampled order IDs, candidate node pairs, carrier start nodes, truth, older records, local scans and groups. Per-arm order fields are sender, opportunity age, observed symbol, read age, delivered packet, choice, first visit, pickup, sink arrival, moving time, recovery time, waiting time and then 13 carrier node samples at 5 s intervals. The fields for masked packets and missing events use −1. Node numbers are zero-based indices into the corresponding LIF file. Use the recorded input SHA-256 digests before joining. All 81,920 order-policy records passed re-scoring. Four starts reproduced in full, with extra checks on 1,840 synchronized motion steps.

### Run from the repository root

Use the [parent environment](../README.md). The first command retrieves pinned data to the disposable directory `work/tmp12graph`. The simulation checks the code and input hashes. Keep assertions enabled.

```sh
python -B work/rss_extension/e12/graph/fetch.py
python -B work/rss_extension/e12/graph/run.py
python -B work/rss_extension/e12/graph/analyze.py
python -B work/rss_extension/e12/graph/verify.py
```

The analysis and verification commands work from the downloaded inputs and committed archive without rerunning the full grid study. The run command verifies identical decoded archives when they already exist.
