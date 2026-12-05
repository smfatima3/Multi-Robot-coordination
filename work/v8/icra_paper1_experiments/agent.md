# AGENTS.md: ICRA layer-aware privacy allocation contract

## Authority and isolation
This contract governs only the current phd_1 paper project: layer-aware privacy allocation for hierarchical multi-robot coordination. It consolidates project-local AGENTS(1).md. The separately attached Paper 3 robot-level allocation contract is out of scope. Do not import another project's theorem, numerical result, code, or scientific framing. Retain source provenance. Conversation retrieval was unavailable during this audit; project-local files supplied the evidence.

## Scientific question and limits
Test whether semantic layers have different coordination value and whether allocating one valid composed privacy resource across layers improves fleet throughput. Use three RQs: phenomenon and causal controls; matched-budget performance; frozen generalization. Use at most two benchmark families. RWARE is the primary benchmark. Validate before optimizing. No invented data, surrogate task results, or hardcoded result values.

## RQ1 calibration authority
The user authorizes expansion of calibration to the actual configured privacy operating domain. Run calibration_design_check.py to verify collection support. This is not empirical GO. Fit and validate the quadratic and general convex models under CALIBRATION_PROOFS.md. validate_surrogates.py must admit a model before any allocator is exported. If neither validates, NO-GO and stop before baseline implementation or subsequent requested stages. Retain the latest user-specified dependency order. No selection certificate may be reused with changed configs or result data.

## Mathematics and privacy
Define every symbol, domain, dimension, and source of randomness. Apply clipping and fresh independent noise at each sender. Define zero-vector clipping and cosine. State fixed-input adjacency, public release timing, adversary, transcript, and excluded physical side channels. Do not claim closed-loop trajectory privacy from a fixed-stream proof. Separate training privacy from deployment communication privacy. Public simulator seeds do not certify a production private sampler.

Use Delta_l=2 C_l as a conservative replacement bound. Compose across layers and all affected releases for the protected robot. Report rho, delta, the certified epsilon bound, window length, actual episode horizon, and full-horizon bound. Windows do not reset privacy. Identical accountant bounds are not a proof of equal realized leakage.

The allocation rho_l proportional to Delta_l sqrt(s_l) is the unique optimum of a positive additive surrogate only. Single-layer fits do not prove joint additivity. Validate interaction residuals and operating-domain coverage. Explicitly exclude or derive zero-coefficient and constrained-boundary cases. Prove each theorem in an appendix. Put every proof necessary for review inside the eight-page submission, including references and appendices. Do not rely on an external proof supplement.

## Code and evidence gates
Configuration drives experiments. Validate finite parameters, positive allocation fractions, and exact budget constraints. Do not clamp a requested rho upward. Preserve separate training and evaluation seed identities. Require complete predeclared seed, method, condition, and episode matrices; never silently drop missing pairs. Reject stale, partial, source-mismatched, or configuration-mismatched checkpoints. Preserve failed-run logs and immutable raw results.

Test the accountant, inverse stability, allocation law, zero-vector cases, message dimensions, environment reset/step behavior, reward semantics, seed identities, completeness gates, and checkpoint reuse. Run an actual short RWARE train/evaluate integration test before claiming executable validation. Tests use mathematical fixtures or actual simulator transitions, never replacement research results. Capture dependency versions and code/checkpoint hashes. Report precisely which tests ran and which did not.

## Experimental design
Freeze calibration and evaluation splits before results. Retain clean, uniform, static heterogeneous, random, contextual-public, empirical grid reference, and derived allocation controls. Separate allocation fractions from alignment weights. An empirical best grid point is not a globally optimal oracle. Compare an independent learner and a strong MARL method; assess the closest reproducible private communication method. Document incomplete or incomparable baselines. Do not call a clone script a reproduced baseline.

Use throughput as the primary task endpoint. Define requested-shelf deliveries per environment step and verify RWARE global reward semantics. Report paired absolute/relative effect, 95% confidence interval, seed count, multiplicity correction, and smallest effect of interest. Require 20 independent seeds for the principal comparison unless justified prospectively. Treat other frontier and transfer points as exploratory when underpowered. Report null effects. Audit finite-sample statistics, including identical and constant paired differences.

Keep fleet size, geometry, and demand separated when making an isolated scale claim. Joint shifts must be labeled joint shifts. Measure actual communication payload and distinguish amortized batched inference from real-time latency and network transport. No hardware or deployment claim without corresponding evidence.

## Eight-page submission structure
1. Introduction and concise abstract: physical task, private message, mechanism, exact contribution, and earned headline evidence. Figure 1 shows privacy boundary and message flow.
2. Related work: nearest mechanism and strongest comparable baselines, with original-source citations.
3. Problem and threat model: adjacency, transcript, message contents, public variables, and release horizon.
4. Method: allocation object, assumptions, theorem statement, algorithm, and computational/communication costs.
5. Experiments: frozen protocol and the three RQs. Results receive more space than motivation.
6. Limitations and conclusion: concrete failure regimes and strictly supported claims.
7. Appendix: complete proofs of every theorem/proposition, including boundary cases.
8. References, within the same eight-page total. Fit proofs and references from the start; do not shrink official margins/fonts.

## Results presentation adapted from strong ICRA papers
Emulate evidence alignment, not an award aesthetic. Guo et al. (ICRA 2025) separates exact mathematics from approximations and tests the derived quantity. SILLM (ICRA 2025) connects throughput, compute, strong baselines, ablations, and realistic execution. SymSkill (ICRA 2026) links a clear integrated mechanism to task composition and failure recovery.

Figure 1: mechanism and privacy boundary. Figure 2: single/joint perturbation evidence with uncertainty and calibrated domain. Figure 3: matched-accountant utility frontier and principal paired effect. Figure 4: frozen transfer and mechanism-specific ablation. Table I: throughput, composed episode privacy, payload, and measured runtime for all completed core baselines. Use measured results only. Put uncertainty and sample sizes in captions. Main-text tables must be generated from immutable raw artifacts.

## Writing and initial-review standard
Formal academic language, active voice, no en or em dashes in manuscript prose. Distinguish proved, assumed, observed, and hypothesized. Never call the method globally optimal, robust, or scalable without the corresponding proof/evidence. Verify all cited claims. Omit identities under double-anonymous review.

Assume the initial submission must stand alone without a rebuttal. A target of 8/10 is a gate, not a score to manufacture. Before submission, independently audit mathematics/privacy, MARL methodology, and robotics evidence, then produce one integrated review. Require >=8/10 and no fatal flaw. Missing results, failed scientific gates, unavailable strong baselines, or an incomplete proof block readiness regardless of presentation. Recheck the current official ICRA author instructions before submission.

## V8 binding revision
Use V8_ROUTE_REVIEW.md as the current execution contract. Freeze 500 releases and C_l=1 before collection; reject stale W=20 outputs. Hold out seeds and interior rho levels. Require joint residual validation, finite-support certificates, and budget-specific convex allocation. Stop after RQ1 pending faithful external baseline implementations. Never describe missing results or code as completed.
