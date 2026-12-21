# E12 · Station service after route-based observations

The four comparisons use 224 held-out starts and 4,480 offered orders per policy, all due by 270 s. Each start has 20 carriers and four picking stations. There are 1,792 paired policy evaluations. Reusing identical first-choice vectors within starts required 1208 distinct scored shifts. Development, warm-ups and reproducibility checks are separate.

The effect is private route matching minus masked access. Layouts have equal weight. Every bracketed interval in the first table is simultaneous within the four-test family. A point is one percentage point.

| Test | Estimate [95% interval] | Requirement | Met |
|---|---:|---|:---:|
| Peer opportunity without local read | +6.63 [+4.01, +9.26] | Lower bound above +2 points | Yes |
| Local read available | -0.73 [-2.77, +1.30] | Inside ±2 points | No |
| Peer minus local | +7.36 [+3.89, +10.93] | Lower bound above 0 | Yes |
| Volume change per carrier | +0.0049 [-0.0013, +0.0112] | Lower bound above −0.1 | Yes |

The support check passed. The combined criterion for a separate camera test was not met.

### Sensitivity to the comparison

The intervals in this and the layout tables are pointwise. Only the first table determines whether to proceed.

| Contrast | Difference in percentage points [95% interval] |
|---|---:|
| All requests, private vs masked | +1.41 [+0.51, +2.30] |
| Private matching vs fixed peer | +1.23 [+0.33, +2.12] |
| Private matching vs greedy recency | -0.04 [-0.38, +0.29] |
| Clean matched report vs masked | +2.66 [+1.76, +3.55] |
| No local read or matched view, private vs masked | -0.51 [-1.93, +0.92] |
| Local read and matched view, private vs masked | -2.76 [-5.67, +0.06] |

### How often did the report have a chance to change the first stop?

| Group | Orders | Matched views | Actual peer reads | Obsolete peer reads | Admitted nonblanks | Different first choice |
|---|---:|---:|---:|---:|---:|---:|
| all | 4480 | 1718 | 1555 | 99 | 1422 | 452 |
| peer | 1246 | 1246 | 1130 | 65 | 1042 | 395 |
| local | 1256 | 472 | 425 | 34 | 380 | 57 |
| both | 472 | 472 | 425 | 34 | 380 | 57 |
| none | 1978 | 0 | 0 | 0 | 0 | 0 |

The both group is a subset of local. In the none group the carrier has no read and the sender has no public opportunity. Orders can still change status through other carriers and station queues. An obsolete peer read was once correct but its item had changed location by release.

### Outcomes across policies

| Policy | Correct first choice | Arrived by cutoff | Served by cutoff | Order closed by cutoff | Served by end | Gained vs mask | Lost vs mask |
|---|---:|---:|---:|---:|---:|---:|---:|
| accept | 3170 | 3588 | 3555 | 3048 | 4394 | 374 | 383 |
| clean | 3468 | 3709 | 3683 | 3177 | 4415 | 348 | 229 |
| fixed | 3128 | 3602 | 3572 | 3031 | 4381 | 46 | 38 |
| masked | 3108 | 3595 | 3564 | 3015 | 4381 | 0 | 0 |
| perfect | 4480 | 3965 | 3934 | 3461 | 4458 | 630 | 260 |
| recent | 3281 | 3651 | 3629 | 3134 | 4406 | 333 | 268 |
| route | 3284 | 3649 | 3627 | 3117 | 4403 | 337 | 274 |
| stale | 2667 | 3467 | 3436 | 2899 | 4380 | 254 | 382 |

The primary event is item service at the station. A correct first choice is the planned location, even if congestion prevents a visit. See the [adapter and policy definitions](README.md).

### 10 × 6 aisles, east picking

| Group | Starts | Orders | Timely masked | Timely private | Gains | Losses | Change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| peer | 112 | 639 | 528 | 557 | 70 | 41 | +4.54 [+1.74, +7.41] |
| local | 112 | 617 | 565 | 557 | 26 | 34 | -1.30 [-3.52, +0.84] |
| none | 112 | 984 | 777 | 772 | 69 | 74 | -0.51 [-2.65, +1.56] |
| both | 98 | 238 | 219 | 213 | 10 | 16 | -2.52 [-6.61, +1.49] |
| all | 112 | 2240 | 1870 | 1886 | 165 | 149 | +0.71 [-0.54, +1.96] |

### 8 × 8 aisles, west picking

| Group | Starts | Orders | Timely masked | Timely private | Gains | Losses | Change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| peer | 112 | 607 | 446 | 499 | 82 | 29 | +8.73 [+5.70, +11.80] |
| local | 112 | 639 | 537 | 536 | 31 | 32 | -0.16 [-2.44, +2.12] |
| none | 112 | 994 | 711 | 706 | 59 | 64 | -0.50 [-2.34, +1.33] |
| both | 97 | 234 | 197 | 190 | 11 | 18 | -2.99 [-7.20, +1.14] |
| all | 112 | 2240 | 1694 | 1741 | 172 | 125 | +2.10 [+0.85, +3.35] |

### Recovery and observability

| Policy | Wrong first visits with pickup | Recovery (m) | Arrival to service (s) | Motion 25 s | 50 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|
| accept | 1310 | 23.02 | 0.42 | 57.86% | 77.25% | 92.25% |
| clean | 1012 | 22.82 | 0.44 | 60.57% | 81.62% | 93.81% |
| fixed | 1352 | 22.88 | 0.42 | 57.35% | 77.05% | 91.77% |
| masked | 1372 | 22.85 | 0.43 | 57.27% | 76.70% | 91.75% |
| perfect | 0 | — | 0.49 | 68.81% | 95.20% | 99.84% |
| recent | 1199 | 23.06 | 0.41 | 58.74% | 78.97% | 92.65% |
| route | 1196 | 22.93 | 0.41 | 58.85% | 79.17% | 92.77% |
| stale | 1813 | 23.13 | 0.42 | 54.27% | 71.13% | 89.12% |

The private route packet alone identified the target with 60.46% accuracy. A blank receives half credit. The motion observer has the carrier ID and two candidate coordinates and uses the closest approach over 5 s samples. Motion comes later and falls outside the packet guarantee. Recovery is the average extra travel from wrong inspection to pickup for completed recoveries. Arrival-to-service time is conditional on service and excludes queueing before arrival.

[Full estimates](results.json) · [Sensor and event audit](audit.json) · [Compressed records](paired.jsonl.gz) · [External comparison](graph/README.md)
