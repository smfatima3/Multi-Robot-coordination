# P0 Pre-Experiment Validation Specification

## Purpose

P0 freezes the privacy semantics, communication transcript, benchmark interface, mathematical quantities, and confirmatory analysis before large experiments start. P0 is a correctness gate, not an experimental phase.

## P0.1 Protected object and adjacency

The mechanism protects the explicit robot-to-robot communication channel. At each communication release, robot i computes three learned context embeddings from its local RWARE observation: global-summary, zone, and individual. Each embedding is L2-clipped to radius C_l and then perturbed with an independent Gaussian mechanism.

For one release, neighboring protected states replace one sender's admissible pre-clipped context with another admissible context. Since the released layer embedding is clipped to radius C_l, the conservative replacement sensitivity is

Delta_l <= 2 C_l.

For a declared window of W releases, the protected object is one robot's W-release communicated context sequence. The window guarantee follows by composition of the W per-release mechanisms. The paper must not describe this as lifetime trajectory privacy.

## P0.2 Scope of the privacy claim

The formal guarantee applies to communicated context vectors and deterministic or randomized post-processing of those vectors. It does not protect information that may be inferable from directly observable robot motion, physical interactions, the public map, or other side channels outside the modeled transcript. The manuscript must state this limitation explicitly.

Training uses benchmark simulation and does not consume a deployment privacy budget. The learned policy parameters are treated as fixed before deployment. Noise during training teaches the policy to operate under the deployment communication mechanism.

## P0.3 Adversary

The default adversary is honest-but-curious and can observe the complete peer-visible communication transcript within the declared window:

- privatized global-summary embeddings;
- privatized zone embeddings;
- privatized individual embeddings;
- public privacy-budget parameters and any static or public-signal allocation schedule;
- group membership and group features if exposed, because these are post-processing of released messages.

The adversary does not obtain the sender's clean embeddings or raw local observation through the communication channel. Observable motion and other physical side channels remain out of scope under P0.2.

## P0.4 Public and protected quantities

Public by default:

- warehouse geometry and action set;
- episode timestep and maximum episode length;
- fixed algorithm configuration;
- privacy budget and static/random allocation distribution;
- number of robots and benchmark condition.

Protected through the communication mechanism:

- learned context embeddings derived from each robot's local operational observation;
- local observation information represented in those embeddings.

A contextual allocation schedule is formally covered only when its scheduling signal is public under the chosen adjacency relation. The package therefore uses public episode progress for the contextual timing control. A private-data-dependent schedule would require a separate privacy analysis and is intentionally absent.

## P0.5 Communication packet

At each release, robot i transmits three floating point vectors after clipping and Gaussian perturbation:

m_i = [m_i^g, m_i^z, m_i^i].

The configured embedding dimension determines payload size. The code reports sender payload bytes per release, network payload bytes after broadcast fanout, message-release count, and decision latency. The paper must not claim that the method uses no communication.

## P0.6 Accountant

The primary accountant is zCDP because independent Gaussian mechanisms compose additively and map directly to the fixed-budget layer-allocation problem.

For layer l:

rho_l = Delta_l^2 / (2 sigma_l^2).

Within one release:

rho_release = sum_l rho_l.

Across W releases:

rho_window = W rho_release.

At fixed delta:

epsilon = rho_window + 2 sqrt(rho_window log(1/delta)).

All matched-budget comparisons hold rho_release, W, and delta fixed. Therefore they also hold the converted epsilon fixed.


## P0.6a Mathematical proof gate

`MATHEMATICAL_PROOFS.md` contains the full proofs used by this package. Before Phase A, `python experiments/theory_audit.py` and the unit tests must pass. The proof gate covers the clipping replacement sensitivity, Gaussian zCDP parameterization, additive composition, conversion to approximate DP, exact matched-budget invariance, post-processing, and the conditional optimum of the local layer-allocation surrogate. The relation `L_l approximately s_l sigma_l^2` remains an empirical assumption and is validated only by Phase A1.

The derived allocator is prohibited from applying a post-hoc minimum fraction or any other heuristic after the theorem solution. If a constrained minimum allocation is later required, its constrained optimization problem must be derived and proved before implementation.

## P0.7 Research questions

RQ1: Do context layers have different marginal coordination value under controlled perturbation, and does heterogeneous privacy allocation itself explain any gain rather than alignment weights or scheduling?

RQ2: At exactly matched composed privacy cost, does the derived layer-aware allocation improve the privacy-utility frontier over uniform allocation and approach the empirical oracle static allocation?

RQ3: Does the frozen allocation retain its advantage under unseen fleet scale, task/layout difficulty, and communication staleness without retuning?

## P0.8 Primary metrics

Primary utility metric: warehouse throughput, measured from successful requested-shelf delivery reward per environment step under RWARE's global reward configuration. The environment smoke test must verify that the installed RWARE version preserves this interpretation before final runs.

Primary privacy metric: composed epsilon at the declared delta over the declared W-release privacy window.

Mechanism metric: coordination-edge F1 relative to the clean-message grouping induced from the same policy state.

Systems metrics: sender bytes per release, network bytes per release, and decision latency.

Secondary metrics: episode deliveries, episode length, clean/noisy group size, edge precision, edge recall, and Jaccard similarity.

## P0.9 Statistical protocol

Phase A uses the screening seed set declared in `configs/phase_a.yaml`. Phase B uses separate predeclared frontier and critical seed sets in `configs/phase_b.yaml`. Phase C uses the frozen Phase B policies on predeclared stress conditions.

For critical comparisons report mean, standard deviation, 95 percent confidence interval, paired mean difference when pairing is valid, and an effect size. Phase B applies Holm correction across the three predeclared paired primary comparisons. The smallest effect of interest is configured before Phase B. No final claim may be based only on a p-value.

## P0.10 Stop rules

Stop or reformulate before Phase B when any of the following holds:

1. layer perturbation curves do not differ beyond the configured practical threshold;
2. the best fixed-budget heterogeneous allocation does not improve meaningfully over uniform allocation;
3. heterogeneous privacy allocation with fixed lambda weights does not contribute independently;
4. the privacy accountant or adjacency definition fails audit;
5. the useful operating region is privacy-vacuous under the declared window and cannot be repaired honestly;
6. the installed benchmark semantics invalidate the throughput or communication measurements.

## RWARE 2.0.0 compatibility lock

The experiments pin `rware==2.0.0` and keep the simulator's built-in communication channel disabled with `msg_bits: 0`. RWARE 2.0.0 dictionary observations may still emit an inactive `local_message` field that its declared observation space omits. The harness disables Gymnasium's passive checker for this upstream mismatch and removes only that inactive field before context extraction. This does not create, suppress, or alter any communication used by the proposed method. The P0 gate verifies the pinned RWARE version and the context contract before scientific runs.
