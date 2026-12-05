GPU update: read GPU_EXECUTION.md. CUDA is required; JOBS_PER_GPU defaults to 2.

# V8 route review and execution contract

The proposed RQ1 route is sound with the following explicit decisions and limits.

1. The default now composes over 500 releases, equal to the episode cap. Each target epsilon is a sender-message episode-cap bound under fixed-input adjacency. The historical CSV field epsilon_window now denotes this 500-release horizon. Physical trajectories, peer observations and training are outside this theorem. Conditioning on a data-dependent observed trajectory is not itself a privacy proof.
2. C_l=1 and delta=1e-5 are frozen. The required sigma range is 7.9451 to 149.1336. There are 36 collection levels: the 32 decile-allocation levels plus four uniform-allocation levels. The collection domain is derived from the experiment.
3. Fit seeds and evaluation seeds are disjoint. Alternating interior rho levels are also withheld from fitting, with both endpoints retained. Signed losses are retained. A nonnegative decreasing convex fitted response is a model restriction, not permission to discard negative observations. Validation includes held-out single-layer conditions and simultaneous multi-layer perturbations.
4. Both models must pass the predeclared empirical residual gate. The fallback is the separately proved separable convex piecewise-linear model in rho-space. It is not an unrestricted multivariate convex model. General convex fractions are recomputed for each budget.
5. Optimizers must lie within both calibrated rho support and fractions [0.1,0.8]. The quadratic unconstrained solution is rejected outside this region. The convex LP enforces these interval constraints directly. Neither empirical interpolation nor bootstrap intervals prove universal physical utility bounds.
6. The allocation surface must be collected before the joint test can be evaluated. Its held-out seeds supply the interaction test; its training seeds supply the later empirical grid comparison. No held-out data fit the response curves. Selected off-grid optimizer performance still requires subsequent evaluation.
7. Run from a fresh extraction. Do not reuse W=20 checkpoints, CSVs, fitted curves or certificates. Changing horizon changes the scientific experiment and can change every result.
8. No baseline or benchmark completion is claimed. Five faithful external reproductions remain outstanding. The notebook stops after RQ1 even on GO, preserving the user's baseline-first dependency before RQ2 and RQ3.

## Execution
Place the separate notebook and ICRA_experimentation_v8.zip in the same directory and Run All on the intended GPU machine. It extracts into a new directory, installs dependencies, records the environment, checks the design, and runs the existing RQ1 shell sequence. Nonzero exits latch failure so later cells cannot continue. It displays real gate outputs and packages collected evidence. No simulated research results are bundled.

## Verification limits
Source and notebook syntax, ZIP integrity, privacy-domain arithmetic and small analytical LP checks were verified. RWARE training, GPU execution, empirical surrogate validity, external baselines and paper-level results were not executed or validated here. Empirical status remains PENDING/NO-GO until actual observations pass. The historical manuscript is not a revised submission.

## Source
Bun and Steinke, Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds, arXiv:1605.02065. Gaussian zCDP composition and conversion are used under the stated adjacency assumptions.
