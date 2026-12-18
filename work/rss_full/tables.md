# Warehouse experiment tables

Service differences are in percentage points. Volume differences are deliveries per 500 actions. Primary intervals have 95% simultaneous coverage within each study by Bonferroni adjustment. The descriptive gain for each policy uses its matched masked condition and a pointwise 95% interval.

The [separate guided-aisle results](e6/README.md) cover E6. See the [protocol](protocol.md) for the planned contrasts and the [archive guide](README.md) for verification.

Codes **all**, **local** and **proposed** denote private accept-all, local fallback and the frozen selective rule. **Truth** uses clean messages. **p** and **l** give peer and local visibility percentages. **d** is the interarrival period in actions and **b** is the per-sender privacy cap.

## E4. Visibility and the value of reading

128 paired starts and 2,560 shifts. [Estimates](data/e4.json) · [Compressed per-start data](data/e4.jsonl.gz)

| Primary comparison | Estimate [interval] | Criterion | Met |
|---|---:|---|:---:|
| Private gain, full visibility for both | +1.50 [-0.84, +3.98] | inside +/-2 | No |
| Private gain, full peer and weak local visibility | +2.81 [+0.97, +4.65] | lower > 2 | No |
| Difference of differences | +2.03 [-0.50, +4.60] | lower > 0 | No |
| Volume difference per shift | +1.75 [+0.83, +2.67] | lower > -1 | Yes |
| Gain under weak minus full local visibility, full peer visibility | +1.31 [-1.69, +4.04] | lower > 0 | No |

| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | Addressed reads | Changed targets |
|---|---:|---:|---:|---:|---:|---:|
| p100_l100_all | 1,219 / 3,593 | 33.93 | +1.50 [-0.28, +3.35] | 19.68 | 343 | 314 |
| p100_l100_local | 1,219 / 3,593 | 33.93 | +1.50 [-0.28, +3.35] | 19.66 | 318 | 314 |
| p100_l100_masked | 1,165 / 3,593 | 32.42 | Reference | 19.54 | 0 | 0 |
| p100_l100_proposed | 1,206 / 3,593 | 33.57 | +1.14 [-0.50, +2.81] | 19.47 | 203 | 202 |
| p100_l100_truth | 1,215 / 3,593 | 33.82 | +1.39 [-0.42, +3.36] | 19.28 | 254 | 236 |
| p100_l25_all | 592 / 3,593 | 16.48 | +2.81 [+1.42, +4.22] | 13.98 | 479 | 461 |
| p100_l25_local | 593 / 3,593 | 16.50 | +2.84 [+1.44, +4.24] | 13.99 | 462 | 461 |
| p100_l25_masked | 491 / 3,593 | 13.67 | Reference | 12.23 | 0 | 0 |
| p100_l25_proposed | 580 / 3,593 | 16.14 | +2.48 [+1.25, +3.72] | 13.30 | 283 | 283 |
| p100_l25_truth | 617 / 3,593 | 17.17 | +3.51 [+2.19, +4.85] | 13.98 | 375 | 364 |
| p25_l100_all | 1,228 / 3,593 | 34.18 | +1.75 [+0.25, +3.31] | 20.23 | 204 | 184 |
| p25_l100_local | 1,228 / 3,593 | 34.18 | +1.75 [+0.25, +3.31] | 20.18 | 185 | 183 |
| p25_l100_masked | 1,165 / 3,593 | 32.42 | Reference | 19.54 | 0 | 0 |
| p25_l100_proposed | 1,207 / 3,593 | 33.59 | +1.17 [-0.03, +2.39] | 19.74 | 102 | 101 |
| p25_l100_truth | 1,209 / 3,593 | 33.65 | +1.22 [+0.03, +2.44] | 19.61 | 83 | 75 |
| p25_l25_all | 528 / 3,593 | 14.70 | +1.03 [+0.06, +1.98] | 13.45 | 260 | 244 |
| p25_l25_local | 529 / 3,593 | 14.72 | +1.06 [+0.08, +2.01] | 13.48 | 245 | 244 |
| p25_l25_masked | 491 / 3,593 | 13.67 | Reference | 12.23 | 0 | 0 |
| p25_l25_proposed | 514 / 3,593 | 14.31 | +0.64 [-0.25, +1.50] | 12.81 | 142 | 142 |
| p25_l25_truth | 538 / 3,593 | 14.97 | +1.31 [+0.72, +1.95] | 12.98 | 114 | 109 |

## E5. Arrival rates

64 paired starts and 1,024 shifts. [Estimates](data/e5.json) · [Compressed per-start data](data/e5.jsonl.gz)

| Primary comparison | Estimate [interval] | Criterion | Met |
|---|---:|---|:---:|
| Interior average gain minus gain at period 13 | +0.58 [-3.61, +4.70] | lower > 0 | No |
| Interior average gain minus gain at period 50 | +2.89 [-2.58, +8.27] | lower > 0 | No |

| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | Requests due per shift |
|---|---:|---:|---:|---:|---:|
| d13_all | 521 / 2,158 | 24.14 | +3.38 [+1.64, +5.33] | 21.50 | 33.72 |
| d13_masked | 448 / 2,158 | 20.76 | Reference | 20.69 | 33.72 |
| d13_proposed | 487 / 2,158 | 22.57 | +1.81 [+0.42, +3.36] | 21.16 | 33.72 |
| d13_truth | 510 / 2,158 | 23.63 | +2.87 [+1.39, +4.53] | 20.98 | 33.72 |
| d22_all | 811 / 1,404 | 57.76 | +5.13 [+0.43, +9.74] | 20.17 | 21.94 |
| d22_masked | 739 / 1,404 | 52.64 | Reference | 18.64 | 21.94 |
| d22_proposed | 777 / 1,404 | 55.34 | +2.71 [-1.14, +6.41] | 19.20 | 21.94 |
| d22_truth | 809 / 1,404 | 57.62 | +4.99 [+0.35, +9.58] | 19.95 | 21.94 |
| d32_all | 710 / 1,036 | 68.53 | +2.80 [-2.40, +7.99] | 15.69 | 16.19 |
| d32_masked | 681 / 1,036 | 65.73 | Reference | 15.56 | 16.19 |
| d32_proposed | 705 / 1,036 | 68.05 | +2.32 [-2.22, +6.69] | 15.84 | 16.19 |
| d32_truth | 715 / 1,036 | 69.02 | +3.28 [-1.44, +7.75] | 15.95 | 16.19 |
| d50_all | 570 / 744 | 76.61 | +1.08 [-2.01, +4.18] | 11.81 | 11.62 |
| d50_masked | 562 / 744 | 75.54 | Reference | 12.19 | 11.62 |
| d50_proposed | 569 / 744 | 76.48 | +0.94 [-1.62, +3.64] | 11.94 | 11.62 |
| d50_truth | 565 / 744 | 75.94 | +0.40 [-2.45, +3.50] | 11.73 | 11.62 |

## E7. Rack reservations

64 paired starts and 576 shifts. [Estimates](data/e7.json) · [Compressed per-start data](data/e7.jsonl.gz)

| Primary comparison | Estimate [interval] | Criterion | Met |
|---|---:|---|:---:|
| Difference of differences | -3.72 [-12.00, +3.91] | lower > 0 | No |
| Reserved minus pooled, private packets | -0.73 [-7.73, +6.42] | lower > 0 | No |
| Volume difference per shift | +0.08 [-2.20, +2.35] | lower > -1 | No |

| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | Duplicate pursuits | Blocked candidates |
|---|---:|---:|---:|---:|---:|---:|
| assigned_all | 605 / 1,776 | 34.07 | +0.62 [-2.59, +3.84] | 18.44 | 0 | 0 |
| assigned_masked | 594 / 1,776 | 33.45 | Reference | 18.47 | 0 | 0 |
| assigned_truth | 620 / 1,776 | 34.91 | +1.46 [-1.53, +4.48] | 18.95 | 0 | 0 |
| pooled_all | 1,130 / 1,776 | 63.63 | -0.23 [-6.08, +5.82] | 23.42 | 781 | 0 |
| pooled_masked | 1,134 / 1,776 | 63.85 | Reference | 23.62 | 686 | 0 |
| pooled_truth | 1,115 / 1,776 | 62.78 | -1.07 [-6.87, +4.76] | 22.81 | 803 | 0 |
| reserved_all | 1,117 / 1,776 | 62.89 | -3.94 [-9.50, +1.75] | 23.50 | 0 | 2860 |
| reserved_masked | 1,187 / 1,776 | 66.84 | Reference | 24.62 | 0 | 2236 |
| reserved_truth | 1,097 / 1,776 | 61.77 | -5.07 [-10.15, +0.00] | 23.41 | 0 | 3329 |

## E8. Privacy budget per sender

64 paired starts and 896 shifts. [Estimates](data/e8.json) · [Compressed per-start data](data/e8.jsonl.gz)

| Primary comparison | Estimate [interval] | Criterion | Met |
|---|---:|---|:---:|
| b0.5 all minus masked | +0.39 [-3.09, +3.70] | lower > 0 | No |
| b1 all minus masked | -0.06 [-3.27, +2.97] | lower > 0 | No |
| b20 all minus masked | +0.34 [-2.96, +3.88] | lower > 0 | No |
| b2 all minus masked | +0.17 [-3.35, +3.42] | lower > 0 | No |
| b4 all minus masked | -0.67 [-4.15, +2.74] | lower > 0 | No |
| b8 all minus masked | -0.34 [-3.32, +2.69] | lower > 0 | No |

| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | Truthful packets (%) | True positives retained (%) |
|---|---:|---:|---:|---:|---:|---:|
| b0.5_all | 560 / 1,789 | 31.30 | +0.39 [-2.17, +2.86] | 18.97 | 25.31 | 13.15 |
| b0.5_proposed | 570 / 1,789 | 31.86 | +0.95 [-1.39, +3.26] | 19.78 | 25.39 | 17.56 |
| b1_all | 552 / 1,789 | 30.86 | -0.06 [-2.44, +2.26] | 19.08 | 26.72 | 18.01 |
| b1_proposed | 574 / 1,789 | 32.08 | +1.17 [-1.17, +3.51] | 19.88 | 27.34 | 19.71 |
| b20_all | 559 / 1,789 | 31.25 | +0.34 [-2.18, +2.92] | 19.39 | 91.56 | 87.85 |
| b20_proposed | 547 / 1,789 | 30.58 | -0.34 [-2.47, +1.87] | 19.50 | 91.80 | 89.82 |
| b2_all | 556 / 1,789 | 31.08 | +0.17 [-2.41, +2.68] | 19.08 | 30.00 | 20.74 |
| b2_proposed | 564 / 1,789 | 31.53 | +0.61 [-1.84, +3.10] | 19.42 | 29.92 | 23.56 |
| b4_all | 541 / 1,789 | 30.24 | -0.67 [-3.30, +1.90] | 19.12 | 37.11 | 27.23 |
| b4_proposed | 570 / 1,789 | 31.86 | +0.95 [-1.12, +3.03] | 19.94 | 36.64 | 26.51 |
| b8_all | 547 / 1,789 | 30.58 | -0.34 [-2.57, +1.95] | 19.59 | 54.77 | 41.23 |
| b8_proposed | 553 / 1,789 | 30.91 | +0.00 [-2.14, +2.15] | 19.34 | 52.81 | 42.54 |
| masked | 553 / 1,789 | 30.91 | Reference | 19.55 | 92.42 | 91.63 |
| truth | 564 / 1,789 | 31.53 | +0.61 [-1.74, +3.13] | 19.80 | 100.00 | 100.00 |

## E9. Active transmission

64 paired starts and 384 shifts. [Estimates](data/e9.json) · [Compressed per-start data](data/e9.jsonl.gz)

| Primary comparison | Estimate [interval] | Criterion | Met |
|---|---:|---|:---:|
| pull minus fixed | -0.22 [-2.82, +2.32] | lower > 0 | No |
| pull minus late | -0.61 [-3.43, +2.20] | lower > 0 | No |
| trigger minus fixed | +0.55 [-0.94, +2.05] | lower > 0 | No |
| trigger minus late | +0.17 [-2.82, +3.18] | lower > 0 | No |

| Condition | On time / due | On time (%) | Gain vs. masking [interval] | Deliveries / shift | Broadcasts per shift | Queries per shift | Mean peak sender charge |
|---|---:|---:|---:|---:|---:|---:|---:|
| every | 613 / 1,808 | 33.90 | +0.72 [-1.66, +3.10] | 20.38 | 20.00 | 0.00 | 4.00 |
| fixed | 582 / 1,808 | 32.19 | -1.00 [-2.77, +0.78] | 19.34 | 8.00 | 0.00 | 4.00 |
| late | 589 / 1,808 | 32.58 | -0.61 [-2.27, +1.00] | 20.17 | 8.00 | 0.00 | 4.00 |
| masked | 600 / 1,808 | 33.19 | Reference | 19.80 | 20.00 | 0.00 | 4.00 |
| pull | 578 / 1,808 | 31.97 | -1.22 [-3.54, +1.06] | 19.05 | 7.58 | 10.27 | 4.00 |
| trigger | 592 / 1,808 | 32.74 | -0.44 [-2.44, +1.60] | 19.84 | 7.98 | 0.00 | 4.00 |
