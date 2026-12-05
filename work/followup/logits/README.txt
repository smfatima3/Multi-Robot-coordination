Frozen V8 probability audit on the archived clean-live trajectories

This secondary descriptive analysis follows the earlier E1 pilot. Replay all
eight clean-live episodes for each of its three training seeds. At every saved
decision compare the categorical action probabilities from the native clean
live forward pass with those from a zeroed peer aggregate and those from the
original E1 same-mask shuffled-peer control. All counterfactuals retain the
receiver's own embeddings. Only the saved action advances the simulator.

Primary quantity: total variation distance (one half the sum of the five
absolute action-probability differences) averaged across every robot decision
within each training seed. It equals the minimum achievable probability of
action disagreement under any coupling of the two categorical policies, on
that state. A magnitude of 0.01 corresponds to a one-percentage-point shift in
probability mass. Report all training-seed estimates. Quantiles and degree
strata are descriptive. No time-step independence or task-utility claim.

Inputs: the extracted V8 code, the original diagnostic source directory, and
the evidence/pilot directory of the preceding E1 bundle. With a Python runtime
matching the pilot, run:

  python probability_audit.py --v8 /path/to/icra_paper1_experiments --diagnostic /path/to/diagnostic --pilot /path/to/evidence/pilot --output /path/to/new-results

The script verifies the original rollout, model, config, trace and seed
identities. It checks per-step graph and greedy actions across all three
interventions against archived data, together with delivery events and episode
termination. Output includes probabilities for independent reanalysis.
