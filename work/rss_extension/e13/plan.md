# E13 | Fresh-start confirmation of local priority

Internal prospective protocol, independent of the separate graph sensitivity analysis. The E12 override audit informed this rule and sample size. Its starts are excluded. Only technical warm-ups 91300003 and 91300004 were used to check the new geometries before the lock. Freeze the protocol, generator, adapter and inherited code by SHA-256 before scoring any fresh start. No interim testing, extensions, exclusions or tuning.

## Intervention and population

Use the E12 native RAWSim-O instrument and all E12 sensor, version, assignment, packet and timing settings (see ../e12/plan.md). Hold each warm-up, demand, carrier assignment, sensor realization, radio draws and slot fixed across conditions. Run the complete fleet closed loop from release, reusing only identical vectors. Include every one of 20 requests released at 150 s. The primary endpoint is station ItemPicked by 270 s inclusive. Volume is ItemPicked by 300 s per robot. Neither endpoint is outbound shipment. Native order closure by 270 s and first-choice correctness are descriptive checks.

Use 12 by 6 aisles with east picking (map 3, seeds 91330000 through 91330383) and 10 by 8 with west picking (map 4, 91340000 through 91340383). These new geometries extend the same generator. At 112 starts per layout the exploratory E12 local estimate was +0.699 points with SE 0.700. For the nearer boundary at +2 points, approximate one-sided power of 80% using a four-test two-sided Bonferroni critical value requires 112 times [0.700 times (2.498 + 0.842) divided by (2 - 0.699)] squared starts per layout, rounded up to 384 in blocks of 32. This planning approximation does not guarantee joint power.

M (masked) uses the most recent successful local read, else the old record. D (route) uses the original E12 opportunity-screened private packet, which can override M. P (priority) keeps a successful local read and otherwise follows D. P and D receive identical packets. Compare P also with greedy last-seen (recent) and adjacent-ID (fixed) private matching, both given the same local priority and opportunity screen. Include clean priority using unperturbed matched reads and original E12 greedy (old_recent) descriptively. One epsilon-2 ternary release per private sender, blanks included. Public exposure and simulated packet noise follow E12. Ignoring a packet saves no privacy budget.

Before packet contents, peer means no successful local read and a matched D-sender opportunity, even if the sender misses. Local means a successful local read, possibly stale. None is the remainder. Keep these labels fixed across comparisons. Local choices under P and M are identical by design. Their different service outcomes can reflect other robots' routes, congestion and service interactions. Local equivalence would bound the net effect in this group, not prove that no individual is affected.

## Analysis

Compute paired differences of pooled order fractions within layout and average layouts equally. For the interaction subtract the local difference from the peer difference on each draw. Use 20,000 paired within-layout bootstrap resamples of complete starts, NumPy default_rng seed 1300319, layouts 3 then 4, percentile intervals using linear interpolation. Preserve pairing across all tests. Use percentage points except for volume. No empty primary group on a draw is allowed. Report all endpoints, including nulls or harms. Require at least 30 contributing starts and at least one discordant on-time outcome per primary group per layout.

Four simultaneous two-sided Bonferroni intervals at family confidence 95% for P minus M. Require all four for confirmation.

1. Peer lower bound above +2 points.
2. Local interval strictly inside [-2, +2] points.
3. Peer minus local interaction lower bound above zero.
4. Volume lower bound above -0.1 items per robot.

Separate family of five simultaneous two-sided 95% Bonferroni intervals for P minus D overall and local, P minus recent overall, P minus fixed overall and P minus M overall. Require the corresponding lower bound above zero for superiority. Report clean priority minus M overall with a descriptive pointwise 95% interval. Show raw wins, losses, overrides and volumes. These research margins have no site calibration. Inference is conditional on these layouts and demands. The separate adapted graph exercise cannot rescue a failed native test. Photorealistic sensing is outside E13.
