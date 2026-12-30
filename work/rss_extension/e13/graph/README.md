# E13 on adapted Lay2Graph-MAPD warehouse graphs

[Design](plan.md) · [Locked hashes](protocol.json) · [Sample size](size.json) · [Full tables](tables.md) · [Results](results.json) · [Paired records](paired.jsonl.gz) · [Checks](checks.json)

**The selective use of private reports helped carriers without a local read when a peer had an opportunity to observe the item.** With local priority, private reports increased on-time arrivals by **5.11 percentage points** in this group. The net effect among carriers with a successful personal read was **−0.37 points**. Its simultaneous interval fell within the prespecified ±2-point margin. Both statements describe new demand on the two existing graph footprints.

## Evidence for the paper

In 2,560 paired starts on two adapted warehouse graphs, a receiver that retained successful personal observations and otherwise used eligible private peer reports (P) reached the assigned sink within 55 s on 23,056 of 51,200 requests. Masking the reports (M) yielded 21,749 timely arrivals. The benefit among requests with a peer opportunity and no personal read was larger on the standard graph (+6.95 points) than on the bottleneck graph (+3.26 points). Across graphs, the difference between the peer and local effects was +5.47 points, with a simultaneous 95% interval of [4.20, 6.72].

| P minus M | Equal-weight estimate | Simultaneous 95% interval | Prespecified requirement |
|---|---:|---:|---|
| Peer, 25,300 orders | +5.11 pp | [4.46, 5.73] | Lower limit above +2 pp |
| Local, 2,999 orders | −0.37 pp | [−1.50, 0.74] | Inside ±2 pp |
| Peer minus local | +5.47 pp | [4.20, 6.72] | Lower limit above zero |
| Completion by 100 s per carrier | +0.0119 | [0.0073, 0.0165] | Lower limit above −0.10 |

All four requirements and the group support checks passed. In each of 20,000 bootstrap draws we resampled complete starts within each graph and averaged graph-specific paired differences equally. The four intervals use Bonferroni adjustment within this graph study. The separate [native experiment](../) has its own outcomes and criteria. The overall P−M deadline effect was +2.55 points [2.25, 2.86] with a pointwise 95% interval. All 22,901 orders without either source of information remained in this overall estimate.

### What changed the deadline?

* **First choice.** Versus masking, P corrected the first address on 6,208 requests and changed a correct choice to an incorrect one on 2,202. Mean travel to recover from the wrong address fell from 9.13 to 7.19 m per order. Mean service time capped at 100 s fell from 64.87 to 63.43 s.
* **Fleet interactions.** P and M made identical first choices on all 2,999 local orders. Traffic from other robots still changed 191 local deadline outcomes, with 90 gains and 101 losses. Equivalence applies to the net effect. Individual orders can still be harmed.
* **The incremental value of priority.** D received the same private packets as P but allowed an eligible nonblank packet to override a personal read. The sources disagreed 205 times. Keeping the personal read was correct in 143 conflicts and wrong in 62. P gained 25 timely local arrivals compared with D (+0.83 points [0.29, 1.40]). The fleet gained 29 timely arrivals (+0.0566 points [0.0039, 0.1133]) and served nine fewer requests by 100 s. The much larger P−M result includes the benefit of accessing reports. The incremental effect of changing receiver priority was small.
* **Other controls.** Against recency matching with identical receiver priority, P gained +0.07 points [−0.03, 0.17] overall. These data leave the choice between those matchers unresolved. The gain over a fixed cyclic sender was +2.22 points [1.92, 2.53]. Clean matched reports improved deadlines by +4.36 points [4.06, 4.67] over masking. These secondary comparisons are exploratory, with pointwise 95% intervals.

## Conditions and scope

The [Lay2Graph-MAPD framework](https://doi.org/10.1007/978-3-032-39395-1_30) supplies [published logistics inputs](https://doi.org/10.5281/zenodo.20159708). The [pinned revision](https://github.com/juknierim/Lay2Graph-MAPD-Framework/tree/f04d860374ab636ddd6199c5643e3b78b5f5505b/ScenarioEvaluationServices/scenario_evaluation/evaluation_mapd) provides the same two 1 m graphs, starting configurations and source pools used in [E12](../../e12/graph/). New seeds generated patrols, scored order samples, alternative addresses, changing inventory, sensor misses and sender randomization. The [previous exploratory audit](../../e12/override_audit/) informed the rule and the sample size. No earlier starts entered these estimates. The study tests new demand conditional on these layouts. The two-address item model, scan process, common release, deadline, recovery, and collision-reserving controller are simulation adaptations. Conclusions remain conditional on those choices.

After a common 60 s patrol, each of 20 carriers received one order. A successful local panel read took precedence under P, even when stale. Without one, the carrier accepted a nonblank report only if the matched sender had a public viewing opportunity. Otherwise it used the initial record. The peer group was fixed before packet contents were known and included sensor misses. For all policies we kept orders, public exposures and random draws paired. Each distinct vector of 20 choices triggered a full closed-loop run. Identical vectors reused one deterministic trajectory. This required 8,579 distinct fleet rollouts across seven policies.

| Code | Assignment and report | Priority |
|---|---|---|
| M | Masked | Personal read, then initial record |
| D | Main matched, private | Eligible nonblank packet first |
| P | Main matched, private | Personal read first |
| R | Recency matched, private | Personal read first |
| R0 | Recency matched, private | Eligible nonblank packet first |
| F | Cyclic, private | Personal read first |
| C | Main matched, clean | Personal read first |

All private conditions send one ternary randomized response per sender (ε = 2) on the public schedule, including blanks. Retaining a personal read saves no privacy budget. The privacy mechanism covers the report symbol conditional on the public inputs. An observer using sampled paths through 60 s identified the true address on 73.21% of P requests versus 69.46% under masking, assigning half credit to ties. Trajectories can reveal information outside the packet mechanism.

## Reproduction

Run from the repository root with Python 3.13.3, NumPy 2.3.0 and SciPy 1.15.3. The inherited adapter sets numerical libraries to one CPU thread. The first command retrieves the pinned E12 inputs into the disposable graph cache. It can be skipped if the cache is complete. Scoring the included records and rebuilding the tables need no download.

```sh
python -B work/rss_extension/e12/graph/fetch.py
python -B work/rss_extension/e13/graph/size.py
python -B work/rss_extension/e13/graph/run13.py --freeze
python -B work/rss_extension/e13/graph/run13.py
python -B work/rss_extension/e13/graph/score13.py
python -B work/rss_extension/e13/graph/check13.py
python -B work/rss_extension/e13/graph/tables13.py
```

The runner verifies the E12 engine and six input hashes. It freezes the design, sizing calculation, policies, seeds and analysis settings before running interventions. The protocol is an internal lock. Scoring, checks and table renderers are separate implementations. Existing outputs are compared with regenerated content. Preserve LF line endings in the archived JSON files. The [checks](checks.json) cover 1,134 decision cases, all 358,400 policy decisions, seed separation from 528 earlier graph starts and independent endpoint counts. Eight starts also underwent reference replay across all seven policies.

Each decompressed JSON line records one start. The three sender mappings store sender ID, public opportunity age, sensed symbol, reading age and private symbol. The policy pattern gives the 20 binary address choices. Each unique pattern points to the 20 event rows and the motion observer codes. Event fields are first visit, pickup, sink arrival, distance, recovery distance and waiting time in seconds or metres. A time of −1 denotes an event absent by the horizon. Observer codes 0, 1 and 2 denote first address, tie and second address. The [runner](run13.py) regenerates full paths on demand, keeping the compressed archive under 2 MB.
