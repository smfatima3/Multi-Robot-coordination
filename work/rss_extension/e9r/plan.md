# E9R · Can public queries or triggers improve timely service under tight caps?

This prospective revision follows E9. Keep the original data and all inconclusive tests.
Use the E9 frozen RWARE controller, public request rules, observation model, matched
workloads and 500-action endpoint. The original opened field means permission to
read, even at silent slots. Count actual nonblank address deliveries to an admitted
receiver separately. A pull adds one logical unicast per request even if requests
are coalesced into one broadcast. Timing, movement, query metadata and shared public
state remain outside the conditional sender message guarantee.

Use 64 new paired starts 5710000–5710063, alternating arrival periods 22 and 13.
Use one silent reference with no transmissions. At each per-sender shift cap
0.5, 1, 2 and 4, use accept-all with six rules. Pull and trigger have two
release tokens each. Compare with releases at 0/200, 100/300 and the added
front-loaded 0/100. Each uses half the cap per release. The five-slot uniform
comparator uses one fifth. Blank broadcasts cost the same as nonblank. No
policy tuning, outcome-dependent extension or reuse of E9 starts.

The primary endpoint is the difference in percentage of orders due by shift end
served by their deadlines. Include unserved orders as misses. Average the four
budget-specific paired differences equally for each of pull and trigger versus
each two-release control. Use 20,000 common paired start bootstrap resamples
stratified by period and simultaneous 95% Bonferroni percentile intervals for
these six tests. A rule improves service across the tested controls only when
all three lower endpoints exceed zero. Also report all 24 cap-specific comparisons
as a separate simultaneous family, uniform and silence diagnostics, shift volume,
per-sender mean and peak charge and logical messages. Cost metrics are descriptive.
A smaller realized charge cannot strengthen a worst-case budget guarantee. Treat
inconclusive intervals as uncertainty. There is no equivalence claim.
