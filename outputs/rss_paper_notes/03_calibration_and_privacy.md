# Calibration, allocation and receiver diagnostics

These studies explain why the RSS experiments moved from embedding calibration to measuring individual rack deliveries. Each model, workload and privacy mechanism has its own comparison.

## Original CoRL task

The original five-robot study used a custom 10 × 10 task grid, a 0.95 alignment threshold, Gaussian perturbation of raw inputs and a self-embedding fallback. Historical Table 1 reports final-window task completion. At matched base noise σ = 0.1 the adaptive-minus-fixed difference was +2.629 percentage points (Welch p = 0.00256). At σ = 1 it was +1.340 points (p = 0.06995). An adaptive fourfold reduction in a layer’s noise can increase its Gaussian privacy cost sixteenfold at fixed sensitivity.

| method | sigma | n | mean | ci95_lo | ci95_hi |
| --- | --- | --- | --- | --- | --- |
| Centralized | 0.0 | 3 | 0.775577 | 0.769394 | 0.779111 |
| Hierarchical | 0.0 | 3 | 0.998029 | 0.996885 | 0.998969 |
| Fixed-DP | 0.0 | 3 | 0.976232 | 0.965937 | 0.983496 |
| Fixed-DP | 0.1 | 8 | 0.728514 | 0.718832 | 0.737804 |
| Fixed-DP | 1.0 | 8 | 0.680941 | 0.669882 | 0.689686 |
| Adaptive-DP | 0.1 | 8 | 0.754801 | 0.746064 | 0.763818 |
| Adaptive-DP | 0.5 | 3 | 0.686638 | 0.660671 | 0.700520 |
| Adaptive-DP | 1.0 | 8 | 0.694345 | 0.687140 | 0.701200 |
| Independent | 0.0 | 3 | 0.710340 | 0.706637 | 0.713162 |
| Independent | 0.1 | 3 | 0.685434 | 0.679586 | 0.692905 |
| Independent | 1.0 | 3 | 0.666289 | 0.654152 | 0.675146 |

The historical ablation and Byzantine variants have incomplete mappings from runs to manuscript rows. For example, the clean fixed row was 0.795 in the paper and 0.825 in one retained notebook run. These files retain both readings. Exact per-run dependency locks could not be recovered. [Ablations](../../work/evidence/historical/ablation_summary.csv) · [Byzantine variants](../../work/evidence/historical/byzantine_table2.csv) · [Historical provenance](../../work/evidence/historical/provenance.json)

## Learned V8 warehouse policy

The RSS implementation used 32-dimensional clipped embeddings, a 0.90 alignment threshold, a zero fallback and Gaussian noise on transmitted values. Eight PPO checkpoints trained for 2,002,944 steps each, with 83,430 parameters per policy. Seven conditions shared 32 held-out starts per checkpoint. Each of clean live/masked/shuffled and private live/masked/shuffled produced 2 deliveries in 256 episodes. Random actions produced 7. Clean masking changed 12,333 of 512,000 same-state actions and changed the episode delivery count on zero starts. The private receiver admitted zero of 768,000 unordered links. No-peer retraining remained conditional on competence. [Full results](../RSS_Modal_results.txt) · [Checkpoints, configurations and per-episode evidence](../RSS_Modal_full_evidence.zip)

Pilot diagnostics, three training seeds. These preceded the eight-checkpoint evaluation.

| arm | episodes | deliveries | same_state_action_changes | edges | eligible_pairs |
| --- | --- | --- | --- | --- | --- |
| clean_live | 24 | 0 | 1 | 26408 | 72000 |
| clean_masked | 24 | 0 | 1 | 27900 | 72000 |
| clean_shuffled | 24 | 0 | 79 | 23916 | 72000 |
| private_live | 24 | 0 | 0 | 0 | 72000 |
| private_masked | 24 | 0 | 0 | 0 | 72000 |
| private_shuffled | 24 | 0 | 0 | 0 | 72000 |
| random | 24 | 2 |  |  |  |

## Two-bay and receiver mechanism checks

The six-condition, 576-episode two-bay control varied which agent had access to a requested side. With hidden orders the matched wrong first route added 3, 5 and 7 steps at distances 4, 6 and 8. A public order board removed those effects. Supervised dispatch used 48 held-out physical routes for 1,440 decisions, with five training seeds. The diagnostic archive also covers native actor training, bottleneck checks, logits and source swaps. [Evidence and scripts](../RSS_coordination_evidence.zip) · [Manuscript result tables](../RSS_peer_message_results.tex) · [Interventions](../../work/followup/verification.json)

The full-budget encoder readout used 24 held-out states and both possible first choices. At an open clean receiver, shelf observations achieved 100% accuracy and 22 steps, while self-state yielded 50% and 30 steps. The native clean gate with shelf content achieved 71.875% and 26.5 steps. Under the 500-release privacy calibration, opening the receiver with shelf data gave 50.019% and 29.997 steps. A one-release sensitivity gave 50.420% and 29.933 steps. A threshold-zero check admitted 393,139 of 786,432 comparisons. Holding admission fixed gave a truthful-content benefit of 0.00182 steps over permutation. [Density check](../../work/receiver_payload_cpu/density_results.json)

Private receiver factorial. Accuracy is a fraction and steps are expected actions to delivery.

| Calibrated releases | Gate | Payload | Admitted / attempted | Accuracy | Steps |
| --- | --- | --- | --- | --- | --- |
| 500 | original | individual | 0/786432 | 0.500000 | 30.0000 |
| 500 | original | global | 0/786432 | 0.500000 | 30.0000 |
| 500 | open | individual | 786432/786432 | 0.500000 | 30.0000 |
| 500 | open | global | 786432/786432 | 0.500188 | 29.9970 |
| 1 | original | individual | 0/786432 | 0.500000 | 30.0000 |
| 1 | original | global | 0/786432 | 0.500000 | 30.0000 |
| 1 | open | individual | 786432/786432 | 0.500000 | 30.0000 |
| 1 | open | global | 786432/786432 | 0.504204 | 29.9327 |
| 0 | original | individual | 84/192 | 0.500000 | 30.0000 |
| 0 | original | global | 84/192 | 0.718750 | 26.5000 |
| 0 | open | individual | 192/192 | 0.500000 | 30.0000 |
| 0 | open | global | 192/192 | 1.000000 | 22.0000 |

## Equal-budget allocation

In the one-order ledger, the best fixed customer split gave 86.66% first-bay accuracy and 33.20 expected steps. A public-priority 85/15 split reached 92.61% and 31.77 steps. Assigning shares independently of priority gave 82.73% and 34.14 steps. An encoder allowed to repeat the urgent order reached 94.18% and 31.40 steps.

| Two-order strategy | Urgent steps | Ordinary steps | 3:1 weighted steps | Both on time |
| --- | --- | --- | --- | --- |
| Fixed customer split | 33.20 | 33.20 | 33.20 | 75.09% |
| Adaptive 85/15 | 31.77 | 36.52 | 32.96 | 67.46% |
| Fixed priority fields | 31.77 | 36.52 | 32.96 | 67.46% |
| Urgent order only | 31.40 | 42.00 | 34.05 | 47.09% |

Both stations were physically independent. A fixed privacy mechanism with priority-aware encoding reproduced the adaptive outputs. An algebraic Gaussian equivalence check covered 3,145,728 coordinates with maximum float64 error 4.55 × 10⁻¹³. [Allocation study](../RSS_adaptive_allocation_findings.txt) · [All budget settings](../../work/adaptive_dispatch/two_order_results.csv)

## Fixed-versus-causal chronological caps

For five analytical dispatch opportunities with one public urgent flag, the experiment compared a cap per chronological slot with a cap conditional on public role. The 48 underlying held-out physical routes gave mean lengths of 22 steps on the correct first choice and 38 on the wrong one. The following are exact modeled expectations. Future order bits were independent and the five-station sequence did not simulate shared traffic.

| Urgent weight | Ordinary weight | ε | Best chronological steps | Adaptive weighted steps | Fixed public-role steps |
| --- | --- | --- | --- | --- | --- |
| 3 | 1 | 0 | 30.0 | 30.0 | 30.0 |
| 3 | 1 | 1 | 29.2027 | 28.4156 | 28.4156 |
| 3 | 1 | 5 | 26.3031 | 25.7062 | 25.7062 |
| 3 | 1 | 20 | 22.2878 | 22.2557 | 22.2557 |
| 3 | 0 | 0 | 30.0 | 30.0 | 30.0 |
| 3 | 0 | 1 | 29.2027 | 26.3031 | 26.3031 |
| 3 | 0 | 5 | 26.3031 | 22.1071 | 22.1071 |
| 3 | 0 | 20 | 22.2878 | 22.0 | 22.0 |

Additional allocation-probe results use a constructed task-aware or comparison encoder. Measurements below refer to the specific readout in that probe.

| Model | Allocation | Accuracy | Mean steps |
| --- | --- | --- | --- |
| task_aware | clipped_clean | 1.0 | 18.0 |
| task_aware | low_payload | 0.505054 | 23.93857 |
| task_aware | uniform | 0.507613 | 23.90747 |
| task_aware | high_payload | 0.509749 | 23.8818 |
| individual_only | clipped_clean | 0.5 | 24.0 |
| individual_only | low_payload | 0.5 | 24.0 |
| individual_only | uniform | 0.5 | 24.0 |
| individual_only | high_payload | 0.5 | 24.0 |

The review’s spherical-cap argument placed the probability of any private edge below 1.105 × 10⁻⁸ per episode under its assumptions. This is a bound. The analytical transfer and timing studies have their own public information restrictions. [Transfer bounds](../../work/adaptive_transfer/receipt.json) · [Timing assumptions](../../work/privacy_timing/original_claim.txt) · [Causal proof](../../work/causal_allocation_bound/proof.txt) · [Revision model and benchmark audit](../../work/revision_audit/versions_benchmarks.txt)

## Further matched controls

In the two-bay hidden-order task, truthful reporting yielded 100% correct first choices and 16 mean actions. Masking and unrelated reports each yielded 50% and 21 actions. All three conditions with a public order board achieved 100% and 16 actions. All six groups eventually delivered. In the supervised task each of five task-aware models reached 100% accuracy with a live report and 50% when masked, saving six actions (18 versus 24). Each self-state-only model obtained 50% in either case. For 36 pairs of opposite-order inputs to the three pilot checkpoints, the native graph admitted both twins on 24 pairs and neither on 12. No graph or greedy-action flip occurred within a pair. In the separate 32-start four-robot native experiment, dense live, masked, scrambled and unrestricted-local conditions delivered 700, 640, 594 and 876 shelves, respectively. The same masking cohort is reused in later diagnostic comparisons. [Learned readout](../../work/followup/learned/results.json) · [Bottleneck evidence](../../work/followup/bottleneck/results.json) · [Same-state probability audit](../../work/followup/logits/results/verification.json) · [Native results](../../work/followup/native/results/summary.json)
