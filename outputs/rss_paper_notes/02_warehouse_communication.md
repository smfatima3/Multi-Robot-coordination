# When peer reports change warehouse deliveries

In the controlled dispatch study, private reports raised the chance of serving a single order by its deadline by **36.46 percentage points** when only peers knew which rack was needed. With an 80%-reliable cue at the carrier, the gain was **2.08 points**. In the continuously replenished warehouse, using private reports when the receiver lacked a recent sighting changed 286 rack choices, yet its shift-level effect was **−0.258 deliveries per 500 steps** across two layouts. A replay connects these findings. For 182 retrospectively selected decisions where the report corrected the choice, the specific outstanding order arrived within 100 actions in **175** replays with the report and **142** with it withheld. [Single-order results](../RSS_prospective_dispatch_results.txt) · [Continuous transfer](../RSS_continuous_transfer_results.txt) · [Order-level replays](../RSS_rack_choice_conversion.txt)

In the continuous studies below, a delivery is a native RWARE requested shelf reaching a goal, which triggers its replacement in the queue. The single-order study scores timely service of one request. The later deadline studies use an externally specified stream of orders and an elapsed-action clock. A 500-step horizon can therefore have a different denominator across studies. Each section reports its own starts and comparison. [Corrected deadline results](../deadline_clock_revision/RSS_deadline_three_experiments.txt)

## 1. Does rack ownership make a peer's observation valuable?

Four mobile robots shared a simulated warehouse. The pilot varied communication while holding the navigation and fitted dispatch table fixed. With assigned racks, a robot could see a requested rack that only its peer was allowed to collect. Under unrestricted service, a robot that saw a requested rack could collect it itself. The fixed dispatch table learned from 2,417 positive candidate observations across eight development starts. It chose a different target from its nearest-candidate teacher only ten times in the dense clean pilot. [Controller audit](../RSS_revision_audit.txt) · [Pilot evidence](../RSS_four_robot_dispatch_pilot_evidence.zip)

| Pilot condition | Deliveries in 20 starts | Mean per 500 steps |
|---|---:|---:|
| Assigned, clean reports every step | 459 | 22.95 |
| Assigned, masked | 371 | 18.55 |
| Assigned, scrambled reports every step | 348 | 17.40 |
| Assigned, clean reports at five releases | 336 | 16.80 |
| Assigned, private categorical reports at five releases | 380 | 19.00 |
| Unrestricted, local sensing only | 551 | 27.55 |
| Unrestricted, clean reports every step, added after pilot | 485 | 24.25 |

The first six arms each delivered at least once on all 20 starts. The sparse private encoder sent one of 81 symbols, including blank, with a truthful-symbol probability of 0.406. [Pilot results and bootstrap estimates](../RSS_four_robot_dispatch_pilot_evidence.zip)

| Original pilot contrast | Additional deliveries per 500 steps, paired 95% interval |
|---|---:|
| Dense clean − masked, assigned | +4.40 [0.90, 7.80] |
| Dense clean − dense scrambled, assigned | +5.55 [1.95, 9.10] |
| Sparse private − masked, assigned | +0.45 [−1.95, 3.05] |
| Sparse private − sparse clean, assigned | +2.20 [−0.90, 5.30] |
| Dense clean assigned − unrestricted local sensing | −4.60 [−9.15, 0.20] |

The post hoc pilot addendum filled the unrestricted clean arm on the same 20 starts. A frozen two-by-two replication then used 24 fresh starts on the same map. The fresh assigned live-minus-masked contrast was primary. The other fresh contrasts have pointwise intervals. The addendum used its own 20,000-draw paired bootstrap, explaining the slightly different interval for the same assigned pilot point estimate. [Ownership protocol](../../work/warehouse_colab_pilot/ownership_protocol.json) · [Totals and paired contrasts](../../work/warehouse_colab_pilot/ownership/results.json)

| Cohort | Assigned clean / masked | Unrestricted clean / masked | Assigned effect | Unrestricted effect | Assigned effect − unrestricted effect |
|---|---:|---:|---:|---:|---:|
| Pilot addendum, 20 starts | 459 / 371 | 485 / 551 | +4.40 [0.85, 7.85] | −3.30 [−9.00, 2.75] | +7.70 [1.30, 13.95] |
| Fresh replication, 24 starts | 548 / 432 | 602 / 635 | +4.83 [1.71, 8.25] | −1.38 [−5.96, 3.63] | +6.21 [1.96, 10.42] |

The fresh interaction supports a specific operational hypothesis. When rack responsibilities restrict who can act, a clean report from a robot passing a colleague's rack can increase team throughput. The estimate is conditional on this map and controller. [Replication audit](../RSS_revision_audit.txt)

## 2. Which radio restrictions explain lost throughput?

This independent privacy diagnosis held out 32 starts on one new geometry. Four assigned robots shared a four-order queue and ran for 500 steps. The frozen controller used a competent dispatch readout. On eight original-map development starts, categorical reports produced 161, 163 and 151 deliveries at two, five and ten releases per sender. Gaussian reports produced 124, 141 and 136. Five releases were selected for each channel before the new-map evaluation. [Study protocol](../../work/privacy_diagnosis/protocol.json) · [Primary and follow-up results](../RSS_privacy_diagnosis.txt)

| Held-out radio condition | Deliveries in 32 starts | Mean per shift |
|---|---:|---:|
| Masked | 640 | 20.000 |
| Clean every step | 696 | 21.750 |
| Original V8 private radio | 640 | 20.000 |
| Five private categorical shelf reports per sender | 566 | 17.688 |
| Five private Gaussian shelf reports per sender | 518 | 16.188 |
| Scrambled private categorical | 626 | 19.562 |
| Clean on categorical five-release clock | 591 | 18.469 |
| Clean on Gaussian five-release clock | 591 | 18.469 |
| Private categorical every step | 470 | 14.688 |

All conditions delivered on 32/32 starts. Intervals below are pointwise 95% intervals from 20,000 paired-start bootstrap draws. The two clean five-release controls used identical clocks. [All paired comparisons](../RSS_privacy_diagnosis.txt)

| Contrast | Additional deliveries per shift [95% interval] |
|---|---:|
| Original V8 − masked | 0.000 [0.000, 0.000] |
| Dense clean − masked | +1.750 [−1.500, 4.781] |
| Categorical at five releases − original V8 | −2.312 [−5.250, 0.438] |
| Categorical at five releases − scrambled | −1.875 [−5.062, 1.281] |
| Categorical at five releases − Gaussian at five releases | +1.500 [−1.812, 4.876] |
| Categorical at five releases − categorical every step | +3.000 [−0.375, 6.312] |
| Categorical at five releases − masked | −2.312 [−5.250, 0.438] |
| Gaussian at five releases − masked | −3.812 [−6.500, −1.188] |
| Categorical every step − masked | −5.312 [−7.656, −2.938] |
| Clean categorical clock − masked | −1.531 [−4.156, 0.781] |
| Clean Gaussian clock − masked | −1.531 [−4.156, 0.781] |
| Categorical at five releases − clean on its clock | −0.781 [−3.188, 1.812] |
| Gaussian at five releases − clean on its clock | −2.281 [−5.313, 0.750] |

The original private receiver admitted **0 of 96,000** possible unordered links. Its 64,000 actions and 16,000 team event counts exactly matched masking. The dispatch controller met its competence criterion. Dense clean superiority and the required categorical superiority comparisons versus original V8, scrambling and tuned Gaussian missed their criteria. Sparse clean reports also completed fewer deliveries than masking. Several mechanisms can therefore affect service before privacy noise is introduced. [Mechanism and scoring audit](../RSS_privacy_diagnosis.txt)

| Radio | Transmitted exact encoded rack / genuine nonblank sender inputs | Nonblank outputs / transmitted packets |
|---|---:|---:|
| Sparse categorical | 106 / 244 | 488 / 640 |
| Sparse Gaussian | 20 / 234 | 612 / 640 |
| Scrambled sparse categorical | 1 / 249 | 486 / 640 |
| Sparse clean on categorical clock | 254 / 254 | 254 / 640 |
| Dense categorical | 302 / 24,659 | 63,193 / 64,000 |

An exact encoded-rack match measures transmission fidelity. Queue validity at receipt and eventual shelf delivery require separate checks. The designs share an upper bound of ε = 20, δ = 10⁻⁵ per sender transcript conditional on the specified inputs. The categorical sampler also has a pure ε bound. These are packet-level guarantees under hidden sampling coins. Visible robot motions and released reproduction seeds fall outside their scope. [Privacy diagnosis and evidence](../RSS_privacy_diagnosis_evidence.zip)

### Fresh clean clock and payload follow-up

On 32 fresh starts of the same held-out map, each sender reported the freshest foreign-owned requested rack or all eligible racks from the same memory. The clean factorial matched sender eligibility across arms. The all-rack payload has variable length. [Follow-up design](../../work/privacy_diagnosis/clock_content_design.json) · [Results](../RSS_privacy_diagnosis.txt)

| Arm | Deliveries in 32 starts | Mean per 500 steps |
|---|---:|---:|
| Masked | 632 | 19.750 |
| One rack, five releases | 615 | 19.219 |
| All racks, five releases | 635 | 19.844 |
| One rack, 500 releases | 622 | 19.438 |
| All racks, 500 releases | 684 | 21.375 |

| Contrast | Additional deliveries per shift, pointwise paired 95% interval |
|---|---:|
| All at 500 − one at 5 | +2.156 [−1.188, 5.562] |
| All at 500 − all at 5 | +1.531 [−1.844, 4.906] |
| One at 500 − one at 5 | +0.219 [−3.188, 3.688] |
| All − one at 500 | +1.938 [0.438, 3.750] |
| All − one at 5 | +0.625 [−0.219, 1.594] |
| One at 5 − masked | −0.531 [−2.469, 1.375] |
| All at 5 − masked | +0.094 [−1.719, 1.750] |
| One at 500 − masked | −0.312 [−3.156, 2.688] |
| All at 500 − masked | +1.625 [−1.656, 5.032] |
| Frequency × payload interaction | +1.312 [−0.781, 3.719] |

The full rack list improved service relative to the single freshest rack at the dense clock. The interaction interval leaves the extent of a frequency-dependent payload effect uncertain. Packet lengths differ, so this comparison cannot establish a gain at fixed bandwidth. [Clean controls](../RSS_privacy_diagnosis.txt)

## 3. Can we predict a benefit before a single-order dispatch?

Three stationary scouts and one carrier faced one uniformly selected request among four racks. All arms opened a single dispatch slot, and the carrier used the same Bayesian receiver and navigator. Each scout's private bit was truthful with probability 0.8, giving pure ε = ln(4) for its one release. Masking hid the otherwise identical packets. The unrelated control used private reports from an independent donor order. The outcome was service by action 34 on the same 768 scenario starts. The ten-percentage-point practical margin and both information conditions were fixed in advance. [Frozen protocol](../../work/prospective_dispatch/protocol.json) · [Decisions and trajectories](../RSS_prospective_dispatch_evidence.zip)

| Carrier's information | Masked | Private | Clean | Unrelated private | Private − masked on-time rate, percentage points |
|---|---:|---:|---:|---:|---:|
| Local cue 80% reliable | 607 | 623 | 768 | 440 | +2.08 [−2.05, 6.19] |
| Peer-only | 185 | 465 | 768 | 216 | +36.46 [29.47, 43.00] |
| Exact local cue, secondary | 768 | 768 | 768 | 768 | 0.00 [−0.57, 0.57] |

Both primary criteria passed. The peer-only lower bound exceeded ten points and the entire 80%-cue interval lay within ±10 points. Conservative paired exact intervals give at least 95% simultaneous coverage for those two comparisons. The exact-cue row uses a pointwise interval. [Results and interval construction](../RSS_prospective_dispatch_results.txt)

| Carrier's information | Changed first targets / first movements | Wrong → correct / correct → wrong | Mean service actions, masked / private / clean |
|---|---:|---:|---:|
| Local cue 80% reliable | 98 / 98 | 48 / 32 | 29.89 / 29.26 / 23.08 |
| Peer-only | 527 / 527 | 328 / 48 | 49.14 / 36.80 / 23.08 |
| Exact local cue | 0 / 0 | 0 / 0 | 23.08 / 23.08 / 23.08 |

Correct first choices took 19–27 actions to service, and incorrect first choices took 35–78. Every arm eventually delivered by action 110. The deadline measures the cost of a wrong first trip. Enumerating the stated observation law yields private/masked first-choice accuracy of 61.6%/25% with peer-only information and 81.44%/80% with the fallible cue. The receiver knew cue reliability by design. The audit reconstructed 9,216 decisions from 3,072 physical routes. [Original audit](../../work/prospective_dispatch/heldout_audit.json) · [Independent elapsed-action check](../../work/deadline_rss_v2/older_windows_audit.json)

## 4. Does the same information rule improve a continuous shift?

Four mobile robots served four active requests with immediate native replacement over 500 steps. Sixty-four fresh starts on each of two fixed layouts gave **128 paired starts and 896 arm episodes**. For an eligible empty-handed receiver, a local lead meant a requested, owned rack observed directly in the last eight steps or the current step, with no later negative sighting. At steps 0, 100, 200, 300 and 400 each sender used its public rack catalog. Private reports used categorical randomized response at ε = 4 per release, at most ε = 20 per sender for packet contents conditional on public inputs. Outcomes are total completed requests. [Protocol](../../work/continuous_transfer/protocol.json) · [Episode audit](../../work/continuous_transfer/audit.txt)

| Receiver policy | Original layout | Side layout | Pooled deliveries | Mean per shift | Difference from masking per shift [interval] |
|---|---:|---:|---:|---:|---:|
| Masked | 1,349 | 1,279 | 2,628 | 20.531 | Reference |
| Private, local lead | 1,351 | 1,274 | 2,625 | 20.508 | −0.023 [−0.148, 0.094] |
| Private, no local lead | 1,300 | 1,295 | 2,595 | 20.273 | −0.258 [−1.695, 1.156] |
| Clean, local lead | 1,351 | 1,279 | 2,630 | 20.547 | +0.016 [−0.047, 0.094] |
| Clean, no local lead | 1,281 | 1,371 | 2,652 | 20.719 | +0.188 [−0.922, 1.266] |
| Private, both classes | 1,287 | 1,315 | 2,602 | 20.328 | −0.203 [−1.508, 1.086] |
| Clean, both classes | 1,271 | 1,371 | 2,642 | 20.641 | +0.109 [−1.016, 1.195] |

The two private class-specific comparisons use simultaneous 95% intervals from 50,000 paired within-layout resamples with equal layout weights. Other rows use pointwise 95% intervals. Pointwise versions of the two primary estimates were −0.023 [−0.133, 0.078] and −0.258 [−1.516, 0.984]. The local-lead effect met the prespecified ±1-delivery equivalence margin. The no-lead arm missed the prespecified superiority threshold of +1 delivery, and the joint claim failed. [Complete results](../RSS_continuous_transfer_results.txt)

| Further exploratory contrast | Additional deliveries per shift, pointwise 95% interval |
|---|---:|
| No local lead − local lead, private | −0.234 [−1.492, 1.008] |
| No local lead − local lead, clean | +0.172 [−0.938, 1.250] |
| Private − clean, local lead | −0.039 [−0.117, 0.000] |
| Private − clean, no local lead | −0.445 [−1.156, 0.258] |
| Private − clean, both classes | −0.312 [−1.070, 0.430] |

Only 14/64 starts on each layout actually exposed a local-lead receiver to a nonblank private report, below the required 32 per layout. All 150 recorded direct leads in that policy were actionable, and only one same-state target choice changed. The low exposure limits interpretation of the small policy effect. [Exposure by layout, class and arm](../RSS_continuous_transfer_results.txt)

The no-local-lead private policy received reports on 121/128 starts. Across 1,338 eligible receiver decisions, a peer had selected a truthful addressed rack at 207. Receivers obtained 303 distinct receiver-rack reports on 288 decisions. Of those reports, 193 concerned a genuinely requested, uncarried shelf. Comparing the same controller state with and without the current report found 286 changed targets and 130 changed actions. The whole-shift estimate includes both consequential and ineffective uses of the channel. [Mechanism counts](../RSS_extended_abstract_evidence.txt) · [Full trace archive](../RSS_continuous_transfer_evidence.zip)

## 5. When did correcting the chosen rack yield an additional delivery?

This retrospective replay reused the preceding 128 starts. The analysis selected all **182 decisions in 104 starts** where a private report changed the choice from no actionable requested rack to an actionable requested rack. Each fork withheld the incoming payload for that receiver at that decision. All later decisions followed the frozen policy in the resulting state. The outcome tracks the first native replacement of the exact order that was pending at the fork. [Replay definition and results](../RSS_rack_choice_conversion.txt) · [Independent replay audit](../../work/continuous_conversion/audit.txt)

| Outcome | Next 100 actions | By shift end |
|---|---:|---:|
| Focal orders served, report / omission | 175 / 142 | 178 / 168 |
| Focal gains / ties / losses across decision pairs | 35 / 145 / 2 | 12 / 168 / 2 |
| Team gains / ties / losses across decision pairs | 62 / 96 / 24 | 70 / 53 / 59 |
| Focal on-time probability difference | +0.181 [0.109, 0.260] | +0.055 [0.011, 0.107] |
| Other-order delivery difference per selected decision | +0.176 [0.034, 0.321] | +0.456 [−0.580, 1.434] |
| Total team delivery difference per selected decision | +0.357 [0.193, 0.534] | +0.511 [−0.543, 1.512] |

Pointwise exploratory 95% intervals resample complete starts within layout, retain starts with zero selected decisions and weight the paired contrast by the number of selected decisions. A single factual shift can contribute to several separate forks. Adding their effects would count incompatible counterfactual shifts together. The corrected-clock audit independently recovered the 175/142 counts over exactly 100 actions. [Archive](../RSS_rack_choice_conversion_evidence.zip) · [Window verification](../../work/deadline_rss_v2/older_windows_audit.json)

| Focal service by shift end | More team deliveries with report | Equal | Fewer | Decision pairs |
|---|---:|---:|---:|---:|
| Served in both, earlier with report | 55 | 17 | 47 | 119 |
| Only with report | 11 | 1 | 0 | 12 |
| Equal time in both | 2 | 32 | 6 | 40 |
| Unserved in both | 0 | 2 | 0 | 2 |
| Served in both, later with report | 2 | 1 | 4 | 7 |
| Only with omission | 0 | 0 | 2 | 2 |

| Exploratory predecision Manhattan distance | Decisions / distinct starts | Mean focal effect at 100 actions | Team effect at 100 actions | Team effect by shift end |
|---|---:|---:|---:|---:|
| Up to eight grid cells | 83 / 61 | +0.181 | +0.410 | +0.711 |
| More than eight grid cells | 99 / 70 | +0.182 | +0.313 | +0.343 |

For 119 decisions, the same order arrived in both branches and arrived earlier with the report. Only 55 of those decision pairs also ended with more team deliveries. Serving one order sooner can matter to a customer-facing service window even when the shift total stays flat or falls. Translating rack-service actions into customer shipment deadlines would require measured travel times and downstream pick, pack and outbound data. [Replay counts and distance subgroups](../RSS_rack_choice_conversion.txt)
