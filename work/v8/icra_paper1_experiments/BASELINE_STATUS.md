# External baseline status

This file prevents an external baseline from being cited as reproduced before it has actually been run fairly.

## EPyMARL MAPPO and IPPO

Status: **supported in principle, not vendored**.

EPyMARL provides a Gymnasium wrapper and supports RWARE-style Gymnasium environments. Use `scripts/clone_external_baselines.sh`, inspect the pinned checkout, and run `scripts/run_epymarl_baselines.sh` only after matching observation, episode horizon, reward, training-step budget, and seed protocol to this paper.

Required fairness audit before paper use:

- same RWARE version and environment ID;
- same training environment-step budget;
- same evaluation episode count;
- same seed set for critical comparisons where possible;
- no privileged observation unless explicitly labeled;
- report parameter count and training/inference cost if materially different.

## DPMAC

Status: **literature/code reference only for this package**.

The official DPMAC repository is structured around its original cooperative MARL tasks and does not provide a native RWARE adapter here. Do not label DPMAC as a reproduced RWARE baseline unless a separate port is implemented, validated against the original repository behavior, and audited for privacy-budget equivalence.

The paper may still discuss DPMAC as directly relevant prior work. A missing fair port must be stated honestly rather than replaced with an unofficial imitation.

## Uniform-DP hierarchy

Status: **core matched-budget privacy baseline implemented in this package**.

This is the essential causal baseline for RQ2 because it holds the architecture, communication representation, accountant, privacy window, training budget, and evaluation protocol fixed while changing only the layer allocation.
