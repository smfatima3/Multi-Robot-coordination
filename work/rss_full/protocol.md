# Full-paper experiments on warehouse service deadlines

This is a prospective local study plan, recorded before evaluating its held-out starts.
The E6 model has its own protocol. Effect sizes are research targets with no
industry calibration. This is an initial fixed-size evaluation. We report
uncertainty even if a test is inconclusive. No stopping for favorable outcomes.

## Common design

Use the corrected 500-action RWARE 2.0.0 controller, original map, four robots,
four active requests, 60/100/140-action deadlines and pre-generated offered
orders. Assign fresh starting seeds 4100000, 4200000, 4400000, 4500000 and
4600000 plus a zero-based replicate index for E4, E5, E7, E8 and E9 respectively.
Use 128 starts for E4 and 64 for each remaining RWARE study. Alternate moderate
and peak loads by replicate parity except E5, which crosses all loads per start.
Engineering checks use unrelated seeds above 9900000. Pair initial conditions,
offered workloads and radio coins within each setting. The primary outcome is
the pooled proportion of due orders served on time. Count all unserved due orders
as misses. Volume is the mean number delivered by action 500. The uncertainty
unit is the complete start. Draw 10,000 paired bootstrap samples, stratified by
load for alternating-load studies, with identical draws across all cells. Use
two-sided 95% simultaneous Bonferroni intervals within each study's primary
family, pointwise intervals for diagnostics. Interpret a volume lower bound
above -1 delivery per shift as the throughput safeguard. A departure from the
plan or a missing outcome must be reported.

## E4. Can pre-release information predict deadline benefit?

Cross 25% and 100% peer visibility with 25% and 100% local visibility.
Visibility here means observation availability. Independently hide rack labels
using random fields indexed by start, channel, 20-action block, robot and rack.
Missing cells supply neither confirmation nor contradiction. Retain collision
sensing and direct inspection under the carrier. Peer reports originate from
the peer view alone. The public geometric alphabet is identical at a given
state. Use masked, truthful accept-all, private accept-all, private local
fallback and the previously fitted selective policy with no refitting.
All senders use all five slots and private packets use epsilon 4. Verify
masked invariance across peer visibility. Track addressed reads, immediate target
changes compared with a masked copy of the same state, and the first outstanding
deadline chosen before each reading. Count each due order once in the primary
endpoint. The same-state comparisons describe decisions and carry no claim of
causality for subsequent service of a particular order.

Let B be private accept-all minus masked service in percentage points. Predict
that B exceeds 2 points with full peer and weak local visibility, lies inside
[-2,2] with both views full, and is larger in the first cell than in the second.
Predict a positive interaction, i.e. the full-minus-weak peer contrast in B is
larger under weak local visibility. Require all four interval tests plus the
volume safeguard for the first cell. The primary family has five contrasts.

## E5. Offered load

Compare periods of 50, 32, 22 and 13 actions at full visibility. Use masked,
truthful accept-all, private accept-all and frozen selective. Use the same five
slots and epsilon 4 per private release. Test whether the average private
accept-all benefit over masking across the two interior loads exceeds that at
each extreme separately (two contrasts). Report actual baseline rates.

## E7. Who may pursue a rack?

Cross assigned, pooled and pooled with one-step exclusive target reservations
with masking, clean and private accept-all, keeping radio addressing by original
sector fixed. Rotate priority at each step. Reservations apply to known targets
and expire before the next step. Record simultaneous duplicate targets, claims
and rejected candidates. Test reserved versus unrestricted pooling on private
deadline rate, the difference of their private-minus-masked effects, and
private volume preservation (three contrasts). This models a shared lock table
with zero latency. Its contents are outside the conditional radio guarantee.

## E8. Channel sensitivity

Use total per-sender caps of 0.5, 1, 2, 4, 8 and 20 divided equally over five
slots. Compare private accept-all and the frozen selective policy with masked and
truthful accept-all. Test six private accept-all gains over masking as one
family. Report empirical truth rates, including blanks, separately from utility.

## E9. Active transmission

Use the public schedules in active.md. Compare two fixed schedules, pull and
sender trigger with a cap of two packets at epsilon 2 each per sender. Include
masked and five-slot uniform epsilon 0.8 comparators. Match the maximum spend
of 4. Use private accept-all in all unmasked arms. Test pull and trigger against
both fixed schedules on service (four contrasts). Report actual releases,
logical requests and maximum sender charges per shift. Lower radio use alone
does not establish a deadline gain. Public poses, sector tickets, requests
derived from these inputs, and physical movement are outside message privacy.
