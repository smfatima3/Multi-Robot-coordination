# ICRA audit, 13 September 2026

Status: scientific NO-GO, revised research draft, not submission-ready.

Scope: latest project-local v4 experiment ZIP, main.tex, proofs, and AGENTS(1).md. Conversation retrieval failed twice, so the final thread messages could not be independently verified. The separately attached AGENTS.md belongs to robot-level Paper 3 and was excluded from this layer-level paper's scientific content.

## Verified mathematical findings
The positive additive-surrogate allocation derivation is correct. The previous manuscript did not explicitly assume or validate joint additivity. The revised manuscript states that assumption, distinguishes a certified privacy upper bound from exact leakage, narrows the transcript claim, defines the zero-vector convention, and moves theorem/proposition proofs into the appendix.

The configured fit domain fails before learning: three layers with C=1 and sigma<=0.75 require R>=10.6666667 per release. The configured target epsilon values imply R between 0.0224812 and 0.990102. No allocation meets both requirements. At epsilon=20 over 20 releases, the 500-release bound is approximately 198.6184 at delta=1e-5. These are mathematical accountant calculations, not task results.

## Source corrections
- Retain training seed identity; evaluation now records evaluation_seed separately.
- Reject nonfinite privacy scalars and invalid tensor allocations; remove silent rho floor.
- Rationalize epsilon-to-rho inversion to reduce cancellation.
- Report full-episode privacy in addition to the nominal window.
- Label batched timing as amortized computation and include staleness preparation.
- Enforce global reward, raw coordinate normalization, and fixed-horizon compatibility.
- Reject incomplete, stale, configuration-mismatched checkpoints and accidental training-log overwrite.
- Record source and evaluation checkpoint hashes.
- Require a complete Phase B matrix and actual matched accountant values; reject missing/duplicate cells.
- Correct constant paired-difference edge cases and reject nonfinite Holm inputs.
- Require completeness in Phase A/Phase C and enforce GO checks in Python phase entrypoints.
- Add a pre-training surrogate-domain gate and joint-fit validation before allocator certification.

## Validation limits and remaining work
All 48 Python source files passed AST syntax parsing. The algebraic domain audit ran and returned the expected NO-GO. Full runtime regression results cannot be certified: the execution environment changed and the current runtime lacks PyTorch/RWARE. Run the included regression suite and an actual short training/evaluation smoke test after installing requirements. No full experiment, raw-results reanalysis, or H100 run was completed. Existing v4 checkpoints must not be silently reused.

The scientific domain mismatch needs a new empirically justified surrogate or mechanism, not merely wider configured thresholds. External baseline reproduction and complete independent-seed results remain absent. The inherited bibliography is retained as a research inventory; the revised main text limits itself to a small set of primary-source-checked references. A full bibliography audit remains necessary before submission.

The manuscript follows the verified eight-page ICRA 2027 total limit, including references and appendices. A separate proof supplement does not replace in-paper proofs. An 8/10 score is not warranted with the current missing evidence.

## Primary sources checked
- ICRA 2027 author instructions: https://2027.ieee-icra.org/contribute/call-for-icra-2027-papers-now-accepting-submissions/
- Guo et al., exact Gaussian expressions and approximation/application validation: https://arxiv.org/html/2409.09871v2
- SILLM, throughput, strong baselines and ablation structure: https://arxiv.org/html/2410.21415v2
- SymSkill, integrated mechanism and recovery evidence: https://arxiv.org/html/2510.01661v2
- zCDP: https://arxiv.org/pdf/1605.02065
- DPMAC: https://www.ijcai.org/proceedings/2023/516
