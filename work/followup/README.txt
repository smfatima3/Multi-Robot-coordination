When does losing a peer message matter for coordination?
Research record | 30 November 2026

Start with peer_message_results.tex and peer_effect_figure.pdf. They form an
editable paper insert and a vector figure. The published RWARE release used
throughout was 2.0.0. No full-budget V8 GPU result is included.

Colab work for the learned V8 coordination claim

1. Full-budget reliance test. Train eight clean V8 policies (seeds 6201 to
   6208). Evaluate each checkpoint on 32 paired warehouse resets under seven
   arms. This is eight training jobs and 1,792 evaluation episodes. The random
   arm reuses the scenarios for each seed. The primary result is clean/live
   minus clean/masked shelves per step. Report all seeds, inspect competence
   against random, check content-shuffling, and audit any private link.
2. Conditional adaptation-to-silence test. Train eight more V8 policies with
   zero peer aggregate during all training updates. Evaluate the resulting
   actors without peer input on the same 32 resets per seed. This is eight
   additional training jobs and 256 additional evaluation episodes. Compare
   equal-budget actor training with ordinary peer access versus learning to
   operate without it. A masked frozen policy alone cannot answer this.

Total if both studies run: 16 full training jobs and 2,048 evaluation
episodes, excluding replay checks. Each V8 job rounds two million steps to
2,002,944 (489 PPO updates). There is no fixed number of Colab sessions.
The eight seeds are a design choice; interval widths determine the precision
actually achieved. The count covers the V8 communication question only.
Allocator calibration, externally reproduced baselines, and transfer address
different claims and are conditional on establishing a useful channel.

Notebook inputs. Place the supplied ICRA_experimentation_v8.zip and the
previous RSS_E1_evidence.zip alongside RSS_coordination_Colab.ipynb in
Colab /content. The optional second experiment also reads this complete
RSS_coordination_evidence.zip. The first experiment supports SEEDS_PER_SESSION
and snapshot recovery. To run experiment two, restore all completed
full-budget E1 seeds, inspect the competence and outcome results, enable its
last cell, and select any outstanding training seeds. Save each seed archive.
The no-peer runner passed a CPU training/evaluation integration check. Its
scientific full-budget CUDA results remain outstanding.

Evidence map

two_bay/        Native two-agent simulator on a custom symmetric layout and
                controlled resets. 576 closed-loop episodes. Each of 96
                scenarios per condition includes balanced fallback/donor
                choices. Report the exact finite-design effect.
learned/        Supervised dispatch, two matched model inputs and five
                independent training seeds. Training labels specify requested
                side. 1,440 model decisions reuse 48 deterministic simulator
                trajectories on held-out distances. Navigation is scripted.
bottleneck/     Initial-state audit of all three earlier V8 checkpoints on the
                two-robot transfer. Swaps, accepted edges, source embeddings,
                received payloads and logits are recorded per request pair.
native/         Fixed scripted four-robot controllers and 32 matched resets
                per arm in the unmodified V8 RWARE environment. All 128
                episodes, actions, queue-validated events, a prespecified
                paired scenario bootstrap and single-message replay audit.
logits/         Same-state action-probability comparisons from the three
                historical V8 pilot checkpoints. Full inference and checksum
                verification of the earlier real clean-live trajectories.
verification.json    Recounted every four-robot trace and replayed 12 complete
                     original-environment episodes spanning all four arms.
sources/        Exact V8 YAML, earlier input hashes and no-peer smoke receipt.

Reproduction. Use the Python, Torch, Gymnasium and RWARE versions recorded
in each study. run_probe.py uses its sibling protocol.json. The learned and
bottleneck runners accept --v8 for the extracted V8 package and --two-bay
for the included reset code. The archive with the earlier V8 data supplies
the three pilot checkpoints, original diagnostic harness, and traces for
the bottleneck and logits studies. For the native study, use sources/base.yaml
and a fresh output directory. Scripts with --help explain input locations.
plot_two_bay.py takes the two_bay directory and a destination PDF.
SHA256SUMS.json contains digests for the other archive members.

Primary sources

RWARE implementation and environment specification:
https://github.com/semitable/robotic-warehouse
RWARE release used:
https://pypi.org/project/rware/2.0.0/
Lowe et al. (AAMAS 2019), on measuring whether the receiver listens:
https://ifaamas.org/Proceedings/aamas2019/pdfs/p693.pdf
Speaker-listener benchmark with asymmetric information:
https://mpe2.farama.org/environments/simple_speaker_listener/
