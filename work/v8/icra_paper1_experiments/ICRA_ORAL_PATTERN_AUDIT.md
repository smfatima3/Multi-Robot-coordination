# ICRA 2025-2026 Strong-Paper Pattern Audit

**Scope:** Current ICRA Paper 1 only: privacy-aware hierarchical multi-robot coordination.
**Purpose:** Extract experiment and presentation patterns from recent ICRA award winners/finalists and 2026 Award Session oral papers. These papers are evidence/presentation exemplars only. Their scientific content must not be copied into the current paper.
**Date:** 2026-09-10

## Terminology
ICRA does not use a universal "spotlight" label in the same way as some ML conferences. For 2026, the official ICRA Award Sessions provide a verifiable oral subset: finalists are scheduled in 10-minute paper slots. For 2025, the official awards page identifies winners and finalists. Therefore this audit uses 2025 award winners/finalists and 2026 award-session oral finalists as the closest strong-paper exemplars.

Official sources:
- ICRA 2025 Awards and Finalists: https://2025.ieee-icra.org/program/awards-and-finalists/
- ICRA 2026 Award Finalists / Award Sessions: https://2026.ieee-icra.org/awards/

## Exemplar 1: Deploying Ten Thousand Robots: Scalable Imitation Learning for Lifelong Multi-Agent Path Finding
**Status:** ICRA 2025 Best Paper on Multi-Robot Systems; also a Best Student Paper recipient.

Sources:
- https://2025.ieee-icra.org/program/awards-and-finalists/
- https://marmotlab.org/publications/78-ICRA2025-SILLM.pdf

Observed design:
- One problem family: lifelong multi-agent path finding.
- Six map types/instances within that family, rather than unrelated benchmark families.
- Train on downscaled maps with 600 agents, evaluate on corresponding large maps with 10,000 agents.
- Main metrics: throughput and planning time per step.
- Main baselines span both learning and search families: SCRIMP, Follower, PIBT, RHCR, TrafficFlow, WPPL.
- Main experiment section has only three substantive blocks: Main Results, Ablation Study, Real-World Mini Example.
- Ablation isolates communication design (SSC vs attention-based communication vs none) and learning procedure.
- Real-world validation is compact: 10 real robots plus 100 virtual robots.
- Page 1 already shows a headline throughput/planning-time comparison figure, so the reviewer sees the main result immediately.

Lesson for our paper:
- Deep evaluation inside one task family is acceptable and can be award-level.
- Compare against strong baselines from more than one methodological family.
- Scale/generalization can be shown by harder instances of the same problem rather than adding benchmarks.
- Put the primary utility plus runtime result on page 1.

## Exemplar 2: No Plan but Everything Under Control: Robustly Solving Sequential Tasks with Dynamically Composed Gradient Descent
**Status:** ICRA 2025 Best Paper on Planning and Control.

Sources:
- https://2025.ieee-icra.org/program/awards-and-finalists/
- https://rbo.gitlab-pages.tu-berlin.de/papers/mengers-icra-25/
- https://arxiv.org/abs/2503.01732

Observed design:
- Uses a clean conceptual domain first (Blocks World) to show the mechanism can solve sequential problems without planning.
- Then tests the same central idea in a real partially observable drawer-opening task under uncertainty and disturbances.
- 100 real-world drawer trials in total; each uncertainty/disturbance setting tested 10 times.
- Ablation compares full active interconnections with reduced interconnections and summed gradients; each variant is tested across multiple initial configurations/tasks.
- The experiment sequence follows the scientific argument: establish the phenomenon/capability, then test robustness under realistic failure modes, then ablate the mechanism.

Lesson for our paper:
- This is a strong precedent for "validate the phenomenon before measuring the full method."
- A clean diagnostic plus one realistic primary task can be stronger than benchmark breadth.
- Stress tests should target the claimed mechanism directly.

## Exemplar 3: SELP: Generating Safe and Efficient Task Plans for Robot Agents with Large Language Models
**Status:** ICRA 2025 Best Paper on Planning and Control finalist.

Sources:
- https://2025.ieee-icra.org/program/awards-and-finalists/
- https://www.cs.purdue.edu/homes/lintan/publications/selp-icra25.pdf

Observed design:
- Exactly two domains: drone navigation and tabletop manipulation.
- Experiment section is explicitly organized around research questions RQ1-RQ5.
- Main task metrics: safety rate, completion rate, execution time, and planning time.
- Additional component metric: LTL translation accuracy.
- Complexity is increased within tasks by varying number of constraints.
- Component ablations map directly to proposed components: voting, constrained decoding, fine-tuning.
- Cross-domain testing evaluates transfer without adding a third/fourth domain.

Lesson for our paper:
- Metrics should correspond directly to claims: privacy, coordination utility, communication/runtime.
- Research-question framing makes the evidence easy to audit.
- Two complementary domains are enough when each has a clear purpose.

## Exemplar 4: Hierarchical DLO Routing with Reinforcement Learning and In-Context Vision-Language Models
**Status:** ICRA 2026 Best Paper on Robot Learning award-session finalist, 10-minute oral slot.

Sources:
- https://2026.ieee-icra.org/awards/
- https://arxiv.org/pdf/2510.19268

Observed design:
- Four explicit questions: hierarchical long-horizon capability; failure reasoning; generalization to more clips/unseen settings; value of learned low-level RL vs heuristic control.
- Low-level skill is validated independently on 100 randomized scenes before system-level claims.
- Long-horizon settings vary instruction type and task horizon (including 4/5-clip transfer).
- System metrics include success rate, average endpoint distance for the low-level skill, episode length, and clips inserted.
- The paper contains both simulation and real-robot experiments, but each directly maps to the same core task.
- 8 pages, 6 figures, 3 tables.

Lesson for our paper:
- Validate a component/phenomenon independently before claiming end-to-end benefit.
- Keep 3-4 research questions at most for an 8-page paper.
- Generalization should be a harder form of the same task.

## Exemplar 5: IMR-LLM: Industrial Multi-Robot Task Planning and Program Generation using Large Language Models
**Status:** ICRA 2026 Best Paper in Automation award-session finalist, 10-minute oral slot.

Sources:
- https://2026.ieee-icra.org/awards/
- https://arxiv.org/pdf/2603.02669
- https://xiangyusu611.github.io/imr-llm/

Observed design:
- One benchmark, IMR-Bench, with 23 industrial scenes, 50 tasks, 1-7 robots, and three difficulty tiers.
- Breadth comes from difficulty structure within one benchmark, not from a benchmark zoo.
- Five metrics align with different pipeline stages: Operation Consistency, Scheduling Efficiency, Executability, Goal Condition Recall, and Success Rate.
- Main table reports all metrics across single-robot, simple multi-robot, and complex multi-robot tiers.
- Baselines are selected for closest functional relevance even though none exactly matches the new industrial setting.

Lesson for our paper:
- RWARE can supply multiple controlled difficulty axes inside one benchmark family.
- Report a small number of metrics that expose both mechanism quality and end-task success.

## Exemplar 6: LASER: Level-Based Asynchronous Scheduling and Execution Regime for Spatiotemporally Constrained Multi-Robot Timber Manufacturing
**Status:** ICRA 2026 Best Paper in Automation award-session finalist, 10-minute oral slot.

Sources:
- https://2026.ieee-icra.org/awards/
- https://arxiv.org/abs/2603.20577

Observed design:
- One application domain, evaluated deeply.
- Validation is explicitly described as three studies: physical prototype fabrication; robustness; scalability/necessity of the tailored solver.
- Full-scale prototype: 2.4 m by 6 m slab, 2 robots, 108 subroutines, 352 screws.
- Computational study checks scalability against a monolithic approach.

Lesson for our paper:
- Three experimental phases are enough when each maps to a central claim.
- The phase names should be scientific questions, not implementation stages.

## Exemplar 7: A Distributed Gaussian Process Model for Multi-Robot Mapping
**Status:** ICRA 2026 Best Paper on Multi-Robot Systems award-session finalist, 10-minute oral slot.

Sources:
- https://2026.ieee-icra.org/awards/
- https://arxiv.org/pdf/2603.07351

Observed design:
- Two complementary mapping settings rather than many benchmarks.
- Primary measure is prediction/mapping error.
- Communication stress is part of the central evaluation: communication interval and communication range are varied and error is reported under those changes.
- Results report uncertainty across seeds; e.g. SST MSE tables report mean with standard error over 4 seeds.
- Comparison includes a distributed neural optimizer (DiNNO) and centralized behavior as a reference.

Lesson for our paper:
- A communication claim should be tested by communication conditions, not only message counts.
- A second benchmark is justified only if it tests a genuinely complementary transfer claim.

# Cross-Paper Pattern

The recent strong ICRA papers examined here share a consistent experimental and writing pattern:

1. **One sentence problem, one clear failure mode, one central insight.** The introduction does not require the reviewer to reconstruct the paper's purpose from many claims.
2. **One primary task family, sometimes one complementary second setting.** Strong papers do not need many unrelated benchmarks.
3. **Experiments are claim-driven.** Typical structure is 3 major studies or 3-5 RQs, not many independent phases.
4. **Mechanism validation precedes system victory where the mechanism is non-obvious.** DLO Routing validates the low-level skill first; No Plan establishes behavior on Blocks World before real-world uncertainty testing.
5. **Main metrics are task-semantic.** Examples include throughput + planning time; safety + completion + execution/planning time; success + episode length; mapping error + communication stress.
6. **Strong baseline design matters more than baseline count.** SILLM compares against both learning and search. SELP compares with direct LLM planners and safety/planning alternatives.
7. **Generalization is usually a harder axis of the same problem:** more agents, larger maps, more clips, more constraints, sparser communication, more complex task tiers.
8. **Ablations isolate actual mechanisms/confounds.** They are not decorative hyperparameter sweeps.
9. **High-information tables/figures carry results.** Strong papers devote substantial visual space to primary results and reduce prose repetition.
10. **Page 1 often contains a visual argument.** SILLM presents the headline throughput/runtime comparison directly on page 1; DLO Routing and IMR-LLM place a system/task figure next to the abstract/introduction.

# Locked Experimental Shape for Current ICRA Paper

P0 remains a formal correctness gate, not a phase. It fixes the privacy subject, adjacency, transcript, sensitivities, accountant, communication model, hypotheses, and held-out split.

There will be exactly **three experimental phases**.

## Phase A: Phenomenon and mechanism validation
Primary benchmark only.

Required compact tests:
- single-layer perturbation under equal privacy cost;
- constant-total-budget allocation surface;
- sigma-vs-lambda factorial;
- static vs random vs contextual heterogeneous allocation;
- optional train/eval cross-condition only if attribution remains ambiguous;
- optional noise-aware cosine only if it passes an independent diagnostic gate.

Gate: if unequal representation sensitivity or a meaningful non-uniform allocation advantage does not survive, stop and reformulate before large-scale benchmarking.

## Phase B: Main matched-budget evaluation
Primary benchmark.

- True composed privacy-utility frontier.
- Exact matched-budget comparison of proposed vs uniform DP.
- Clean reference and strongest causal controls.
- Strong external MARL/coordination baseline plus closest fair privacy-MARL baseline.
- Primary metrics: task throughput/success, valid composed privacy, communication cost, decision latency.
- Mechanism metrics: coordination edge recovery only where it explains the central result.

## Phase C: Generalization and stress
Frozen method, no per-condition tuning.

Use a small set of meaningful shifts within the primary benchmark, prioritizing:
- fleet size;
- warehouse size/request difficulty;
- communication delay/staleness;
- robot speed/role heterogeneity if supported by the benchmark.

Use a second benchmark only if it tests a complementary transfer claim not answerable in the primary benchmark.

# Benchmark Decision

## Primary benchmark: provisional lock on RWARE, pending P0 privacy compatibility
RWARE is directly aligned with logistics/fleet coordination and provides configurable warehouse size, number of agents, number of requested shelves, communication, and reward structure.
Source: https://github.com/semitable/robotic-warehouse

Before the lock becomes final, P0 must demonstrate that the protected private record and communication transcript map naturally to RWARE. If the privacy model would be artificial in RWARE, reject the benchmark rather than forcing it.

## Second benchmark: not locked
Maximum benchmark count is 2, not a requirement to use 2. The second benchmark will be added only after Phase A if the primary benchmark cannot establish a needed transfer/generalization claim. A heterogeneous warehouse extension such as TA-RWARE may be considered only if it adds a defensible heterogeneity test without changing the central problem.

# H100 Compute Policy

H100 availability will be used for:
- adequately powered critical seed counts;
- reliable reproduction/tuning of strong baselines on validation data;
- frozen held-out scale/stress experiments;
- privacy/accountant and result-generation reproducibility checks.

It will not be used to justify additional benchmark families, oversized models, or decorative sweeps.

# Paper Presentation Implications

The manuscript should use no more than four major research questions:
- RQ1: Does layer-wise privacy sensitivity differ under equal privacy expenditure?
- RQ2: Does the final layer-aware allocation improve robot utility at exactly matched composed privacy?
- RQ3: What component actually causes the gain, after separating privacy allocation, alignment weights, and temporal scheduling?
- RQ4: Does the frozen method survive scale, communication, and heterogeneity shifts?

For an even tighter paper, RQ1 and RQ3 may be combined into one mechanism-validation question, leaving three RQs total.

Target evidence layout:
- Fig. 1: system, privacy boundary, communication transcript, plus concise failure/insight visual.
- Fig. 2: phenomenon validation.
- Fig. 3: composed privacy-utility frontier.
- Fig. 4: frozen generalization/stress.
- Table I: main matched-budget comparison.
- Table II: causal/component controls.
- Optional Table III only if generalization cannot be represented clearly in Fig. 4.

The paper should not allocate a standalone section to Byzantine robustness, the old n=3 ablations, or the old centralized-vs-hierarchy headline. Those do not support the revised central claim.
