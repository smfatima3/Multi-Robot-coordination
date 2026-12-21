# Why did an eligible packet displace a more reliable local reading?

**Audit finding.** The [native receiver](../policy.py) and [graph receiver](../graph/trial.py) implement the same priority rule specified in the [native plan](../plan.md) and [external plan](../graph/plan.md). A public viewing opportunity admits a nonblank packet even if the carrier has read a panel itself. The receiver never compares the reliability of the two sources. This rule is the reason for the overrides. The audit found no discrepancy between the planned and executed decisions or the scored primary deadline effects.

The following local-priority comparison was motivated by those results and uses the same starts. It is exploratory. The original [E12 outcomes](../tables.md) and the original decision on camera testing remain unchanged.

## One recorded decision

In RAWSim-O start 7601013, scored order index 16, carrier 10 had seen address B two seconds before dispatch. Peer 1 had also read B, 131 seconds earlier. The stock was still at B. The private randomizer emitted A. The original receiver checked A first and station service occurred 130 seconds after release, missing the 120-second cutoff. In a replay changing just this choice, service occurred after 44 seconds. Two other orders that were timely under the original decision missed their deadlines in this replay. Shared traffic and queues make one corrected decision an unreliable proxy for the fleet result. This case illustrates the mechanism and was selected after the audit. [Inspect all native conflicts](native_conflicts.csv).

## From local observation to conflicting message

| Diagnostic | RAWSim-O | Adapted Lay2Graph-MAPD |
|---|---:|---:|
| Requests with successful local read | 1,256 | 591 |
| Local record correct at release | 1,184 | 522 |
| Matched peer viewing opportunity | 472 | 217 |
| Successful peer read among these opportunities | 425 | 212 |
| Eligible nonblank messages | 380 | 192 |
| Local correct among those messages | 353 | 166 |
| Packet correct among those messages | 306 | 151 |
| Disagreements changing the first choice | 57 | 45 |
| Correct choice replaced by wrong one | 52 | 30 |
| Wrong choice corrected | 5 | 15 |

The native local read identified the right rack on **92.9%** of the 380 directly comparable orders. The corresponding message did so on **80.5%**. Among 126 of these orders with a local reading at most 30 seconds old, the local record was right on 126 and the private symbol on 107. This retrospective age breakdown is specific to the simulated inventory dynamics. It is not a calibrated freshness threshold.

| Why the first choice changed | Native correct → wrong | Native wrong → correct | Graph correct → wrong | Graph wrong → correct |
|---|---:|---:|---:|---:|
| Randomization changed one address into the other | 44 | 2 | 23 | 0 |
| A blank observation became an address | 3 | 1 | 1 | 1 |
| The transmitted address retained the scan value | 5 | 2 | 6 | 14 |

The retained scans in the correct-to-wrong column were obsolete by release. A blank input can still emit an address because the private mechanism randomizes over three symbols. Both directions of error were included, even when randomization accidentally fixed a stale reading.

For an eligible order, let the local address be A. Changing the choice requires transmission of B. With ε = 2 this happens with probability exp(2)/(exp(2)+2) if the raw observation was B, and 1/(exp(2)+2) otherwise. Conditional on the observed native scans, nine correct local choices faced an opposite scan and 432 faced either a matching scan or a blank. Of the incorrect local choices, two faced a correct scan and 29 faced the other possibilities. The resulting expectation is **53.09 harmful changes and 4.66 fixes**, compared with 52 and 5 observed. The graph expectations were 28.19 and 15.34, compared with 30 and 15 observed. These counts agree with the intended randomization mechanism. This does not measure the privacy of the robots’ trajectories.

## Why the local equivalence test was inconclusive

The prespecified claim required the **entire simultaneous 95% interval** to be inside −2 to +2 percentage points. The estimate in RAWSim-O was −0.73 [−2.77, +1.30]. Even the exploratory interval for just that comparison, [−2.33, +0.85], crosses −2. The four-test adjustment alone cannot explain the result. On the external graph study the estimate was −2.33 [−5.24, +0.57]. There the estimate itself lies outside the margin.

* Among 1,256 native local-read orders, 57 became timely, 66 became late and 1,133 kept their deadline status. Different orders within a start share traffic. Uncertainty is based on 224 paired starts, resampled within each layout, rather than 1,256 independent trials. The bootstrap standard error was 0.80 points. The estimate was only 1.27 points from the lower margin.
* Within the 57 conflicts, one deadline was gained and 17 lost. Among the remaining 1,199 orders whose first choice stayed the same, 56 deadlines were gained and 49 lost. These comparisons describe two whole-fleet policies. We tested the effect of disabling overrides separately below.
* Successful local read means that a panel was read previously. It does not guarantee that the inventory was still current. The group also includes 784 requests without a matched peer opportunity. For the 472 with both sources available, the original pointwise contrast was −2.76 [−5.67, +0.06]. This secondary estimate is imprecise.
* The primary station event is RAWSim-O’s native ItemPicked notification at item removal. Order closure occurs separately. Among local orders, 1,102 vs 1,093 met the masked vs private item-service deadline, while 980 vs 987 met the order-closure deadline. The interpretation is sensitive to which event matters operationally. All primary analyses kept the specified event.

## Controlled CPU replays

We used the two existing simulation entry points. The same transmitter assignments, observation cache, privacy randomization and release schedule feed all private contrasts. The alternative receiver knows whether it obtained a local read. It has no access to correctness, true inventory, private sender age or later events.

| Rule | Meaning | Native local / 1,256 | Native all / 4,480 | Graph local / 591 | Graph all / 10,240 |
|---|---|---:|---:|---:|---:|
| M | Mask all reports | 1,102 | 3,564 | 380 | 4,415 |
| D | Original private receiver | 1,093 | 3,627 | 366 | 4,665 |
| P | Keep any successful local read, use D otherwise | 1,111 | 3,644 | 374 | 4,680 |
| L | Allow reports only on orders with a local read | 1,085 | 3,556 | 372 | 4,411 |

**Native local orders.** P minus M was +9 deadlines even though every local order made the same first choice in the two conditions. These changes came through the fleet response to other orders. D minus P was −18 deadlines from enabling local overrides in that fleet. Together they account for the original −9. The L minus M control also lost 17 local deadlines when only overrides were enabled. Removing each conflict individually from D gained 17 focal deadlines, lost one and left 39 unchanged. Individual removals are separate interventions and cannot be summed to estimate a whole-fleet effect.

**External local orders.** P minus M was −6 and D minus P was −8, adding to −14. Removing each conflict individually gained 13 focal deadlines, lost six and left 26 unchanged. Traffic effects can have different signs across operating conditions.

### Exploratory changes in timely service

The new intervals are unadjusted, two-sided, paired 95% bootstrap intervals using 20,000 start resamples within each layout and equal layout weights. The native endpoint is item service within 120 s and the graph endpoint is sink arrival within 55 s. Estimates are in percentage points. Counts pool orders and can differ slightly from the equally weighted rates.

| Contrast | RAWSim-O | Graph |
|---|---:|---:|
| P vs D, local orders | +1.43 [0.53, 2.42] | +1.35 [−0.16, 2.92] |
| P vs D, all orders | +0.38 [0.02, 0.78] | +0.15 [0.03, 0.27] |
| P vs M, local orders | +0.70 [−0.66, 2.06] | −0.98 [−2.79, 0.87] |
| P vs M, peer group | +6.48 [4.37, 8.58] | +5.26 [4.13, 6.39] |
| P vs M, all orders | +1.79 [0.94, 2.66] | +2.59 [1.93, 3.24] |

The local-priority rule improved the number of timely services over the original receiver by 17 and 15, respectively. Both native policies served 4,403 orders by the end. In the graph adaptation total sink arrivals by the end fell from 7,892 to 7,886 with local priority. Neither new local-versus-masking interval lies wholly inside ±2 points. These results motivate a fresh, prospective comparison of local priority, recency and masking under independently sampled demand. They do not justify declaring local equivalence, removing the original result or claiming that adaptive privacy allocation improved coordination.

## Reproducibility and files

* [Post hoc design](design.md), [estimates and diagnostics](results.json), [independent checks](verification.json).
* [Native conflicts](native_conflicts.csv), [graph conflicts](graph_conflicts.csv). Each row reports one conflict. Indices are zero-based. Addresses 0 and 1 denote A and B, and −1 means missing. Native service times are seconds since warm-up start, so subtract 150 for elapsed service. Graph times are seconds since release. The two delta columns compare D to removing only the focal override.
* [Native replay records](native.json.gz) and [graph replay records](graph.json.gz) contain the frozen input digest, script hashes and one record per start. The refs field maps each policy or single removal to an identical choice vector. Original M and D trajectories remain in the parent archives. New entries store first choices, event records and a digest of the complete replay. Native event order follows the [original schema](../README.md). Graph events store first visit, pickup, service, travel, recovery and waiting.

Every original native first choice was re-derived on all 224 starts. The 49 affected starts reproduced their warm-up observations and both original arms, including native service records and motion samples. We simulated 99 additional distinct native vectors, including the controls and individual interventions. The other 175 starts have identical choices under P and D, and under L and M. All 512 original graph starts were regenerated and verified. The 41 affected graph starts required 86 additional vectors. The scripts check the original files and never replace the frozen policy or original results.

To regenerate tables and verify decision counts using the archived data, follow the [E12 environment instructions](../README.md) and run from the repository root.

```sh
python -B work/rss_extension/e12/override_audit/analyze.py
python -B work/rss_extension/e12/override_audit/crosscheck.py
```

For a full replay, first prepare a fresh native build as described in [E12](../README.md). Use the following commands, then repeat the analysis commands. The graph fetch uses a disposable local input cache.

```sh
python -B work/rss_extension/e12/override_audit/replay.py native --build scratch12 --workers 3
python -B work/rss_extension/e12/graph/fetch.py
python -B work/rss_extension/e12/override_audit/replay.py graph
```
