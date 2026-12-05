# One coherent study: layer-aware privacy allocation

The story is conditional: unequal layer response motivates an additive surrogate; its exact optimizer motivates a matched-accountant allocation comparison; frozen shifts test its scope. The theorem does not prove task improvement.

| Paper component | Executable evidence | Current status |
|---|---|---|
| Appendix: Gaussian accountant and allocation law | theory_audit.py; tests/test_privacy.py; tests/test_theory.py | Implemented; current runtime not certified |
| Surrogate applicability | surrogate_domain_audit.py; derive_allocation.py joint residual check | Current configuration is NO-GO |
| RQ1 layer response | phase_a_single_layer.py | Implemented, unrun |
| RQ1 joint budget surface | phase_a_allocation_surface.py | Implemented, unrun |
| Allocation versus alignment; timing ablations | phase_a_mechanism_controls.py | Eight internal controls implemented, unrun |
| RQ2 main results | phase_b_frontier.py; confirmatory_report.py | Implemented, blocked by RQ1 |
| RQ3 benchmark shifts | phase_c_generalization.py; generalization_report.py | RWARE transfer implemented; scale conditions also change layout/demand and are joint shifts |
| Five recent baselines | configs/baseline_registry.json | Candidates only: verification and ports missing |
| Figures and tables | analysis/paper_outputs.py | Added; requires complete measured outputs |

Do not call this a complete latest-baseline benchmark package. Existing external scripts do not constitute reproduced baselines. No measured paper result has been supplied, so the effect of corrections on result magnitude is unknown. Rerun affected evaluations and statistics; do not reuse v4 seed labels or partial checkpoints.

The original planned local fit range cannot justify current private operating points. The notebook deliberately stops at that failure. A scientific redesign and new validation are prerequisites for an uninterrupted run to final figures; no notebook can repair this by ignoring an exit code. Do not change mathematical assumptions merely to produce a plot.

The inherited literature inventory and five candidate entries need an original-source freshness audit before calling them the latest or directly comparable. DPMAC remains the nearest private-message reference requiring a fair RWARE port. MAPPO/IPPO remain standard references, not newly published methods.
