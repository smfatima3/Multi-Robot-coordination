# E13 graph sensitivity test

This prospective check of the receiver suggested by the [E12 override audit](../../e12/override_audit/) uses new scenarios on the same two 1 m Lay2Graph-MAPD adaptations. The published graphs, starts and 500-order pools belong to the same footprints as E12. We generate new patrols, requests, paired alternative addresses, item histories, sensor errors and radio coins. This tests repeatability over new demand conditional on two fixed layouts. It cannot establish generalization to other sites. The archive and protocol hashes provide a local design lock. This arm is separate from the native study.

Use all 1,280 starts per layout in increasing order from 97,130,000 (standard) and 97,140,000 (bottleneck). This fixed size targets a simultaneous half-width of 1.10 percentage points at the prior audit variance, rounding up to multiples of 256 per layout. The calculation in size.py uses only the earlier graph estimate of the local standard error. No sequential stopping or tuning.

Retain the [E12 graph design](../../e12/graph/plan.md) for sensing, inventory, matching, timing, randomization, movement and recovery. Score 20 requests per start after 60 s of common patrol. All policies receive the same exogenous draws, including one uniform pair per sender shared across private arms. Each assignment is a derangement on 20 carriers. Each private sender emits one ε = 2 ternary randomized response including blanks. Assignment and public eligibility precede access to contents. Priority receivers still receive all packets. Report privacy is conditional on the public schedule, independent of any claim about motion or trajectories.

* M masks the report. Use the personal read when available and otherwise the initial stock record.
* D is the original matched private receiver. Use the packet on a public opportunity if nonblank, with M as fallback.
* P changes D by retaining every successful personal read, independent of whether that read is still correct. The remaining decisions are identical to D.
* R and R0 use the original recency assignment with P and D respectively.
* F applies P to a cyclic assignment. C applies P to clean reports with the main assignment.

Freeze strata across arms using the main assignment before observing the packet. Local has a successful personal read. Peer has no successful personal read and a public peer opportunity. None covers all others. Within a start, rerun the full fleet for every distinct vector of 20 first choices, with physical recovery on discovering a wrong address and simultaneous routing reservations. This preserves interference between orders even when one carrier's choice stays fixed. Include all failures and blank reports.

The endpoint is sink arrival within 55 s of dispatch, including the boundary. Volume is completion through 100 s per carrier. Within each layout compute paired differences of proportions over orders within each stratum. Average the two layout estimates with equal weights. Draw 20,000 paired bootstrap replicates of starts independently within layout, using NumPy default_rng seed 97135031 and multinomial frequencies in batches of 250. Keep orders and arms together. Use two-sided Bonferroni percentile intervals at the 0.625th and 99.375th percentiles for the four P minus M effects. Require all four bounds plus 30 contributing starts and at least one deadline switch in both primary groups on each graph.

1. Peer lower bound above +2 percentage points.
2. Local interval strictly inside (−2, +2) percentage points.
3. Peer minus local lower bound above zero.
4. Volume lower bound above −0.10 deliveries per carrier.

Other effects are exploratory with pointwise 95% percentile intervals. Report P−M, D−M, P−D, P−R, P−F, C−M, P−C, R−R0, D−R0, R−M and F−M for all orders and strata, interaction and volume, including results by footprint. Count choice changes, correct first choices, deadline gains and losses with and without a choice change, and mean movement, recovery, waiting and time to service capped at 100 s. Preserve the E12 exploratory nearest-address motion observer through 60 s with samples every 5 s and half credit on ties. This observer and packet accuracy are diagnostic only.
