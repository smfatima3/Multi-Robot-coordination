# Deadline prediction, deployment and transfer

## Protocol and endpoints

Four mobile robots served an external stream of requests in RWARE 2.0.0. Each policy on a paired start received the same jobs, initial state and transmission clock. Four requests were available initially, then one every 22 actions under moderate load or 13 under peak load. An order had 60, 100 or 140 actions available. Jobs due by elapsed action 500 enter the on-time denominator, including unserved orders. Volume counts all native deliveries through 500 actions.

The proposed receiver estimates the effect of opening the next report on its earliest-due eligible ticket from direct rack sightings, remaining time, public geometry and candidate count. Each sender used five fixed-time randomized-response packets at ε = 4 each, conditional on public information. Ninety-six training starts, 96 validation starts and 32 competence starts preceded the frozen final tests. The alternate dispatcher made 19.875 deliveries per masked competence shift and chose a different target in 52 of 253 competitive choices.

## E1. Can the receiver predict which reports help?

Among 1,031 eligible readings in 128 new starts, 779 had no addressed report. A single intervention saved 24 focal deadlines and lost six. Moderate/peak loads contributed 452/579 opportunities. At least 60 starts per group and load had exposure. Each interval uses paired start resampling within load. Primary intervals are adjusted together within this experiment.

| Contrast | Percentage points and 95% interval | Status |
| --- | --- | --- |
| Benefit in predicted-high group | +2.68 [+0.53, +5.09] | Primary |
| Benefit in predicted-low group | +0.64 [+0.00, +1.44] | Secondary, pointwise |
| High minus low | +2.05 [-0.23, +4.48] | Primary |
| High minus coverage-matched local score | +0.65 [-0.25, +1.57] | Primary |

The high group benefited on these starts. Discrimination between groups and the advantage over a simple score remained uncertain. The joint prediction criterion failed.

## E2. Does selective reading improve service on a whole shift?

Across 384 paired starts, selective reading met 227 additional deadlines relative to masking. Accepting all eligible reports met 22 more than selective reading. The prespecified service advantage over the competing gates failed.

| Receiver | On time | Due | On time (%) | All deliveries |
| --- | --- | --- | --- | --- |
| all | 3557 | 10694 | 33.26 | 7503 |
| clean | 3522 | 10694 | 32.93 | 7437 |
| local | 3558 | 10694 | 33.27 | 7506 |
| masked | 3308 | 10694 | 30.93 | 7350 |
| planner | 3491 | 10694 | 32.64 | 7475 |
| proposed | 3535 | 10694 | 33.06 | 7490 |
| random | 3414 | 10694 | 31.92 | 7375 |
| urgent | 3494 | 10694 | 32.67 | 7410 |

| Selective minus | On time, percentage points [interval] | Volume, deliveries per shift [interval] |
| --- | --- | --- |
| all | -0.21 [-1.03, +0.63] | -0.03 [-0.49, +0.42] |
| local | -0.22 [-1.03, +0.61] | -0.04 [-0.50, +0.41] |
| masked | +2.12 [+0.68, +3.50] | +0.36 [-0.15, +0.88] |

All means all eligible private reports. Local reads without a recent local lead. Urgent uses time remaining. Random matches the development admission rate in expectation. Planner estimates deadline value before reading. Clean uses the proposed receiver with truthful contents. Masked hides reports. Five E2 comparisons form one simultaneous 95% family. The throughput comparison with masking is secondary.

## E3. Does the receiver transfer?

Each cell has 64 starts, split equally across loads. Only the new geometry with the congestion-aware dispatcher is the principal transfer setting. Its comparison with the validation-selected local rule covers both deadline rate and the one-delivery throughput margin. The other comparisons have pointwise intervals.

### New layout, congestion-aware dispatcher

| Receiver | On time | Due | On time (%) | All deliveries |
| --- | --- | --- | --- | --- |
| all | 612 | 1812 | 33.77 | 985 |
| local | 604 | 1812 | 33.33 | 964 |
| masked | 594 | 1812 | 32.78 | 976 |
| proposed | 590 | 1812 | 32.56 | 930 |

| Selective minus | On time, percentage points [interval] | Volume, deliveries per shift [interval] |
| --- | --- | --- |
| all | -1.21 [-3.42, +1.06] | -0.86 [-1.91, +0.14] |
| local | -0.77 [-3.16, +1.76] | -0.53 [-1.59, +0.50] |
| masked | -0.22 [-3.70, +3.22] | -0.72 [-2.25, +0.83] |

### New layout, original dispatcher

| Receiver | On time | Due | On time (%) | All deliveries |
| --- | --- | --- | --- | --- |
| all | 539 | 1789 | 30.13 | 836 |
| local | 539 | 1789 | 30.13 | 841 |
| masked | 557 | 1789 | 31.13 | 914 |
| proposed | 562 | 1789 | 31.41 | 864 |

| Selective minus | On time, percentage points [interval] | Volume, deliveries per shift [interval] |
| --- | --- | --- |
| all | +1.29 [-0.89, +3.59] | +0.44 [-0.34, +1.14] |
| local | +1.29 [-0.89, +3.59] | +0.36 [-0.42, +1.06] |
| masked | +0.28 [-3.52, +4.17] | -0.78 [-2.59, +0.95] |

### Original layout, congestion-aware dispatcher

| Receiver | On time | Due | On time (%) | All deliveries |
| --- | --- | --- | --- | --- |
| all | 645 | 1804 | 35.75 | 1319 |
| local | 649 | 1804 | 35.98 | 1311 |
| masked | 605 | 1804 | 33.54 | 1285 |
| proposed | 629 | 1804 | 34.87 | 1282 |

| Selective minus | On time, percentage points [interval] | Volume, deliveries per shift [interval] |
| --- | --- | --- |
| all | -0.89 [-2.38, +0.72] | -0.58 [-1.28, +0.11] |
| local | -1.11 [-2.44, +0.17] | -0.45 [-1.17, +0.27] |
| masked | +1.33 [-0.50, +3.26] | -0.05 [-1.17, +1.08] |

### Original layout, original dispatcher

| Receiver | On time | Due | On time (%) | All deliveries |
| --- | --- | --- | --- | --- |
| all | 589 | 1803 | 32.67 | 1165 |
| local | 601 | 1803 | 33.33 | 1181 |
| masked | 557 | 1803 | 30.89 | 1179 |
| proposed | 596 | 1803 | 33.06 | 1170 |

| Selective minus | On time, percentage points [interval] | Volume, deliveries per shift [interval] |
| --- | --- | --- |
| all | +0.39 [-1.49, +2.41] | +0.08 [-1.19, +1.28] |
| local | -0.28 [-1.95, +1.51] | -0.17 [-1.34, +0.88] |
| masked | +2.16 [-0.44, +4.84] | -0.14 [-1.33, +0.95] |

## Counts by demand level

Each policy emitted twenty sender packets per shift. Admissions count receiver opportunities, and received counts distinct addressed reports. Median tardiness includes on-time services at zero and excludes unserved requests.

| Study / layout / dispatcher / load / receiver | Shifts | On time / due | Delivered | Late served | Due unserved | Median tardiness | Admissions | Received |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e2/original/original/moderate/all | 192 | 2259/4211 | 3621 | 1186 | 766 | 0 | 2308 | 545 |
| e2/original/original/moderate/clean | 192 | 2253/4211 | 3612 | 1201 | 757 | 0.0 | 817 | 266 |
| e2/original/original/moderate/local | 192 | 2259/4211 | 3622 | 1186 | 766 | 0 | 2083 | 493 |
| e2/original/original/moderate/masked | 192 | 2105/4211 | 3541 | 1291 | 815 | 0.0 | 0 | 0 |
| e2/original/original/moderate/planner | 192 | 2229/4211 | 3601 | 1207 | 775 | 0.0 | 441 | 207 |
| e2/original/original/moderate/proposed | 192 | 2249/4211 | 3592 | 1172 | 790 | 0 | 803 | 326 |
| e2/original/original/moderate/random | 192 | 2188/4211 | 3548 | 1195 | 828 | 0 | 758 | 238 |
| e2/original/original/moderate/urgent | 192 | 2213/4211 | 3541 | 1171 | 827 | 0.0 | 841 | 296 |
| e2/original/original/peak/all | 192 | 1298/6483 | 3882 | 2584 | 2601 | 38.0 | 2276 | 538 |
| e2/original/original/peak/clean | 192 | 1269/6483 | 3825 | 2556 | 2658 | 40 | 955 | 237 |
| e2/original/original/peak/local | 192 | 1299/6483 | 3884 | 2585 | 2599 | 38.0 | 2052 | 494 |
| e2/original/original/peak/masked | 192 | 1203/6483 | 3809 | 2606 | 2674 | 45 | 0 | 0 |
| e2/original/original/peak/planner | 192 | 1262/6483 | 3874 | 2612 | 2609 | 41.0 | 661 | 231 |
| e2/original/original/peak/proposed | 192 | 1286/6483 | 3898 | 2612 | 2585 | 40.5 | 949 | 315 |
| e2/original/original/peak/random | 192 | 1226/6483 | 3827 | 2601 | 2656 | 43 | 986 | 268 |
| e2/original/original/peak/urgent | 192 | 1281/6483 | 3869 | 2588 | 2614 | 40 | 1372 | 368 |
| e3/new/congestion/moderate/all | 32 | 344/709 | 479 | 107 | 258 | 0 | 390 | 89 |
| e3/new/congestion/moderate/local | 32 | 336/709 | 458 | 96 | 277 | 0.0 | 345 | 72 |
| e3/new/congestion/moderate/masked | 32 | 334/709 | 466 | 116 | 259 | 0.0 | 0 | 0 |
| e3/new/congestion/moderate/proposed | 32 | 325/709 | 436 | 88 | 296 | 0 | 137 | 45 |
| e3/new/congestion/peak/all | 32 | 268/1103 | 506 | 238 | 597 | 0.0 | 393 | 80 |
| e3/new/congestion/peak/local | 32 | 268/1103 | 506 | 238 | 597 | 0.0 | 369 | 77 |
| e3/new/congestion/peak/masked | 32 | 260/1103 | 510 | 249 | 594 | 0 | 0 | 0 |
| e3/new/congestion/peak/proposed | 32 | 265/1103 | 494 | 229 | 609 | 0.0 | 172 | 44 |
| e3/new/original/moderate/all | 32 | 305/698 | 410 | 93 | 300 | 0.0 | 365 | 94 |
| e3/new/original/moderate/local | 32 | 305/698 | 410 | 93 | 300 | 0.0 | 338 | 87 |
| e3/new/original/moderate/masked | 32 | 317/698 | 456 | 128 | 253 | 0 | 0 | 0 |
| e3/new/original/moderate/proposed | 32 | 319/698 | 434 | 104 | 275 | 0 | 131 | 53 |
| e3/new/original/peak/all | 32 | 234/1091 | 426 | 192 | 665 | 0.0 | 354 | 80 |
| e3/new/original/peak/local | 32 | 234/1091 | 431 | 197 | 660 | 0 | 321 | 77 |
| e3/new/original/peak/masked | 32 | 240/1091 | 458 | 218 | 633 | 0.0 | 0 | 0 |
| e3/new/original/peak/proposed | 32 | 243/1091 | 430 | 187 | 661 | 0.0 | 144 | 47 |
| e3/original/congestion/moderate/all | 32 | 406/710 | 638 | 208 | 96 | 0.0 | 372 | 66 |
| e3/original/congestion/moderate/local | 32 | 410/710 | 632 | 200 | 100 | 0.0 | 345 | 64 |
| e3/original/congestion/moderate/masked | 32 | 379/710 | 615 | 213 | 118 | 0.0 | 0 | 0 |
| e3/original/congestion/moderate/proposed | 32 | 402/710 | 617 | 193 | 115 | 0 | 131 | 42 |
| e3/original/congestion/peak/all | 32 | 239/1094 | 681 | 442 | 413 | 33 | 357 | 73 |
| e3/original/congestion/peak/local | 32 | 239/1094 | 679 | 440 | 415 | 32 | 330 | 68 |
| e3/original/congestion/peak/masked | 32 | 226/1094 | 670 | 444 | 424 | 37.5 | 0 | 0 |
| e3/original/congestion/peak/proposed | 32 | 227/1094 | 665 | 438 | 429 | 33 | 166 | 44 |
| e3/original/original/moderate/all | 32 | 368/711 | 582 | 196 | 147 | 0.0 | 390 | 105 |
| e3/original/original/moderate/local | 32 | 380/711 | 598 | 200 | 131 | 0.0 | 346 | 97 |
| e3/original/original/moderate/masked | 32 | 371/711 | 628 | 233 | 107 | 0.0 | 0 | 0 |
| e3/original/original/moderate/proposed | 32 | 388/711 | 609 | 200 | 123 | 0.0 | 137 | 56 |
| e3/original/original/peak/all | 32 | 221/1092 | 583 | 362 | 509 | 33 | 357 | 86 |
| e3/original/original/peak/local | 32 | 221/1092 | 583 | 362 | 509 | 33 | 320 | 75 |
| e3/original/original/peak/masked | 32 | 186/1092 | 551 | 365 | 541 | 35 | 0 | 0 |
| e3/original/original/peak/proposed | 32 | 208/1092 | 561 | 353 | 531 | 35 | 149 | 47 |

## Correction and evidence

The first implementation recorded delivery at the index of its action and excluded jobs due exactly when the shift ended. On the old deployment starts, the proposed rule and accept-all went from 1,226 and 1,209 timely services out of 3,560 to 1,220 and 1,206 out of 3,581 using the corrected clock. All three affected studies were rerun on disjoint fresh starts, including training and validation. The corrected analysis covers 5,344 policy trajectories plus 697 explicit single-reading forks. The individual paired start is the uncertainty unit.

[Corrected results and latency measurements](../deadline_clock_revision/RSS_deadline_three_experiments.txt) · [Clock audit](../deadline_clock_revision/RSS_clock_correction.txt) · [Analysis](../../work/deadline_rss_v2/analysis.json) · [Reproduction archive](../deadline_clock_revision/RSS_deadline_three_experiments_evidence.zip)
