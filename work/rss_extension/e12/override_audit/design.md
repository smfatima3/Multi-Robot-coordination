# E12 diagnostic follow-up · scope recorded after the original results

This investigation was designed after examining E12, including its choice conflicts and deadline counts. It is a diagnostic reanalysis of the same starts. It cannot replace either frozen comparison or trigger camera testing.

We check that public contacts, local reads, blank handling, privacy randomization, sender indices and rack choices match the original protocol. A conflict is a private first choice different from the masked first choice on an order with an actual local read. No knowledge of the true location, service or read correctness may enter any new decision. We retain all original starts, including those without conflicts.

* M masks reports. D is the original E12 private receiver.
* P keeps a successful local read, otherwise it acts exactly as D. P can be implemented without a truth label or the sender’s private scan. All radio costs remain the same as D.
* L is a diagnostic control allowing private overrides only on orders with a successful local read. Everyone else behaves as in M.
* For each disputed choice individually, remove only that override from D while preserving all other first choices. Compare the focal order and the remainder of the fleet. The individual contrasts need not add to the whole-policy effect.

In each affected start reproduce D and M, including their paths and native events. Simulate every distinct new choice vector in closed loop. Reuse the recorded outcomes of identical vectors because the simulator receives only the fixed start, assignments and choices. Retain the original observation and release in every private comparison. Verify the original policy outputs and classification across all starts. On the external graph scenario, also replay all starts in the original simulator implementation. Distinguish the graph endpoint from native station service.

For local orders, D minus P measures the total effect of enabling those overrides when peers are also helping other orders. P minus M measures cross-order effects because local choices are identical. Compare L minus M to D minus P to check whether changing other decisions changes the override effect. Provide gains, losses, and 20,000 paired start bootstrap draws within each layout with equal layout weight. Follow the original four-test interval calculation for M versus D. All new intervals are exploratory pointwise intervals. Do not present them as confirmation of a new rule or use them to select further seeds.
