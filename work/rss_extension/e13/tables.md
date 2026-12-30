# E13 · Native RAWSim-O results

[Study guide](README.md) · [Design](plan.md) · [Numerical results](results.json) · [Graph sensitivity](graph/tables.md)

The main comparison gives priority to a successful local read (P) versus masking (M). Service means station item removal by 270 s inclusive. Entries show percentage points except for items per robot. Each layout contributes half of the estimate. Intervals resample paired starts within each layout.

## Primary family

| P − M | East 12 × 6 | West 10 × 8 | Combined [simultaneous 95% interval] | Criterion | Met |
|---|---:|---:|---:|---|:---:|
| Peer opportunity, no local read | +4.63 | +6.64 | +5.63 [+3.96, +7.31] | Lower > +2 | Yes |
| Local read | −1.14 | −0.41 | −0.78 [−1.86, +0.28] | Inside (−2, +2) | Yes |
| Peer minus local | +5.76 | +7.05 | +6.41 [+4.29, +8.47] | Lower > 0 | Yes |
| Items per robot by 300 s | +0.0010 | +0.0033 | +0.0021 [−0.0008, +0.0051] | Lower > −0.10 | Yes |

Support checks passed = True. Joint confirmation = True. The local test concerns changes in service when other robots change their first choices. P and M give every locally informed carrier the same initial destination.

## Other comparisons

The first five comparisons form a separate simultaneous 95% family. The clean control uses a pointwise 95% interval. Superiority requires a strictly positive lower bound.

| Contrast | East | West | Combined [interval] | Superiority |
|---|---:|---:|---:|:---:|
| P − D, all | +0.34 | +0.40 | +0.37 [+0.08, +0.68] | Yes |
| P − D, local | +1.09 | +1.24 | +1.16 [+0.44, +1.91] | Yes |
| P − R, all | +0.00 | +0.46 | +0.23 [−0.04, +0.50] | No |
| P − F, all | +0.94 | +1.65 | +1.30 [+0.68, +1.92] | Yes |
| P − M, all | +1.02 | +1.81 | +1.41 [+0.80, +2.04] | Yes |
| C − M, all (descriptive) | +2.36 | +3.19 | +2.77 [+2.32, +3.24] | Descriptive |

## Requests and paired changes

Counts pool orders, so subgroup count ratios can differ from the equally weighted estimates. A gain means only P met the deadline. A loss means only M did. The remaining group has no local read and no assigned peer opportunity.

| Layout | Group | Contributing starts | Requests | M | P | Gains | Losses | Gains / losses with unchanged first destination |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| East | peer | 383 | 2,054 | 1,672 | 1,767 | 209 | 114 | 64 / 60 |
| East | local | 383 | 2,024 | 1,868 | 1,845 | 47 | 70 | 47 / 70 |
| East | none | 384 | 3,602 | 2,853 | 2,859 | 197 | 191 | 197 / 191 |
| East | all | 384 | 7,680 | 6,393 | 6,471 | 453 | 375 | 308 / 321 |
| West | peer | 384 | 1,959 | 1,397 | 1,527 | 267 | 137 | 58 / 66 |
| West | local | 384 | 1,934 | 1,640 | 1,632 | 89 | 97 | 89 / 97 |
| West | none | 384 | 3,787 | 2,595 | 2,612 | 221 | 204 | 221 / 204 |
| West | all | 384 | 7,680 | 5,632 | 5,771 | 577 | 438 | 368 / 367 |
| Pooled | peer | 767 | 4,013 | 3,069 | 3,294 | 476 | 251 | 122 / 126 |
| Pooled | local | 767 | 3,958 | 3,508 | 3,477 | 136 | 167 | 136 / 167 |
| Pooled | none | 768 | 7,389 | 5,448 | 5,471 | 418 | 395 | 418 / 395 |
| Pooled | all | 768 | 15,360 | 12,025 | 12,242 | 1,030 | 813 | 676 / 688 |

## All seven policies

Each policy faces the same 15,360 requests. First choice refers to the planned destination, including plans for orders never dispatched. Closure is the simulator’s administrative order event. Gains and losses compare P to the indicated row.

| Policy | Correct first choice | Picked by 270 s | Closed by 270 s | Picked by 300 s | P gains | P losses |
|---|---:|---:|---:|---:|---:|---:|
| M · Masked | 10,580 | 12,025 | 10,249 | 15,034 | 1,030 | 813 |
| P · Keep local | 11,274 | 12,242 | 10,463 | 15,067 | 0 | 0 |
| D · Original receiver | 11,115 | 12,185 | 10,395 | 15,061 | 238 | 181 |
| R · Recency with local priority | 11,230 | 12,207 | 10,437 | 15,059 | 168 | 133 |
| F · Fixed peer with local priority | 10,632 | 12,043 | 10,256 | 15,037 | 992 | 793 |
| C · Clean with local priority | 11,786 | 12,451 | 10,697 | 15,106 | 442 | 651 |
| R0 · Original recency | 11,077 | 12,158 | 10,373 | 15,051 | 372 | 288 |

## Disagreements with the original receiver

Among 3,958 orders with a successful local observation, 254 local reads were stale. P and D differed on 193 first choices. Keeping the read restored 176 correct choices and displaced 17 correct choices. Across all local orders P gained 84 deadlines and lost 38 versus D. These are fleet policy comparisons. Some outcomes change without any change in that order’s choice.

Across 768 common warm-ups the engine simulated 2,153 distinct closed-loop shifts. Identical decision vectors within a start shared one shift.
