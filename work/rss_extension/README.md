# When does sharing a rack observation help a warehouse robot?

[Interactive simulation replay](https://smfatima3.github.io/Multi-Robot-coordination/#fleet) · [Earlier experiments](../rss_full/README.md) · [Original deadline study](../../outputs/rss_paper_notes/README.md)

We ran **2,240 new CPU simulations across 128 matched starts**. The two experiments have different clocks and endpoints. E11 uses the E10 trajectories a second time. Engineering pilots are excluded. Each comparison pairs the same start and demand across policies. The intervals below use 20,000 paired bootstrap resamples and simultaneous 95% coverage within each experiment’s primary family. A point is one percentage point.

| Question | Finding | Evidence |
|---|---|---|
| E9 revised · Does changing when a sender speaks help? | The public trigger lost 2.32 points [−4.44, −0.36] to broadcasts at actions 0 and 200, averaging four sender caps. The other five primary intervals included zero. | [Design](e9r/plan.md) · [All schedules](e9r/tables.md) · [Costs](e9r/costs.md) · [Data](e9r/paired.jsonl.gz) |
| E10 · When do private reports improve service? | With chance-level local information and full peer coverage, private access gained 8.87 points [7.11, 10.70] over masking. Raising peer coverage from 25% to 100% increased the gain 4.86 points more [2.40, 7.48] for a weak cue than for an 80%-reliable cue. | [Design](raw/design.md) · [All arms](raw/e10.md) · [Validation](raw/validation.json) · [Data](raw/paired.jsonl.gz) |
| E11 · What can a motion observer infer? | Given two candidate addresses and the carrier’s identity, a 100-second path identified the requested rack with 94.36% accuracy under private operation and 83.90% under masking. A single private packet yielded 82.63%. The paired motion advantage over the packet was 11.73 points [10.05, 13.45]. | [Observer and results](raw/e11.md) · [Independent calculation](raw/check_observer.py) |

**Follow-up study.** The [trajectory pilot and benchmark audit](paths.md) led to the [E12 test on new warehouse layouts](e12/README.md). Across two new RAWSim-O layouts the private-minus-masked effect on timely service was +6.63 points [+4.01, +9.26] with a peer opportunity and no local read, and −0.73 points [−2.77, +1.30] with a local read. These are simultaneous 95% intervals. The local interval extends below −2 points, so a negligible effect remains unconfirmed. The study above covers E9R through E11 only.

## How to interpret the experiments

**E9R.** In RWARE 2.0.0, 64 new starts generated 1,600 shifts with 1,796 orders due per condition. Pull used 18.22 logical messages per shift including queries, compared with eight for fixed timing. Neither active schedule met its success criterion. The revision keeps original E9 available and separates public eligibility from admitted nonblank messages.

**E10.** In adapted RAWSim-O v1.0.14, 64 new starts generated 640 shifts. There were 44,800 order records, including 4,480 per treatment. Four stations served fleets of 20 or 50 robots. The primary event was native item service within 120 seconds of release. The earlier four-robot study measured rack arrival. Here is the weak-cue, full-coverage comparison.

| Robots | Masked | Private | Clean | Private gain over masking |
|---|---:|---:|---:|---:|
| 20 | 996/1,280 | 1,137/1,280 | 1,208/1,280 | +11.02 points |
| 50 | 1,159/3,200 | 1,374/3,200 | 1,429/3,200 | +6.72 points |

The primary estimate gives each fleet half the weight. Pooling all orders gives 356 additional timely services out of 4,480 (+7.95 points). With an 80%-reliable local cue at full coverage, the descriptive equal-weight gain was +0.27 points. Of 1,787 first choices corrected under private access, 601 orders became timely, 126 became late and 1,060 retained their status. Queues couple orders, so these counts describe paired outcomes without isolating the effect of one choice.

The warehouse system reserves the true pod. The robot verifies one of two addresses and physically travels to the other if necessary. Peer observations are synthetic and independent of visibility. Fleet size and demand increase together on a single layout. This experiment does not establish deployment performance or a benefit from adaptive privacy allocation.

**E11.** All 2,240 first-wave requests per policy contribute. The conditional privacy analysis covers two ternary randomized-response releases with ε = 2 each and a composed sender bound of 4. Public motion falls outside that guarantee. The observer sees locations sampled every five seconds. Its information differs from that of an observer reading a single packet.

## Reproduction

The [E9R environment and commands](e9r/README.md) and [RAWSim-O build, replay and analysis instructions](raw/README.md) describe the frozen inputs, native replay checks and full simulation entry points. The recorded protocols are local design locks. No external preregistration is claimed. Use Python 3.13.3 with the pinned dependencies and keep assertions enabled. From the repository root, the following commands score the saved records and verify the observer.

```sh
python -m pip install -r work/rss_full/requirements.txt
python -B work/rss_extension/e9r/report.py
python -B work/rss_extension/e9r/costs.py
python -B work/rss_extension/raw/e10.py
python -B work/rss_extension/raw/validate.py
python -B work/rss_extension/raw/e11.py
python -B work/rss_extension/raw/check_observer.py
```

The [trace exporter](raw/trace.py) verifies the first held-out start at each fleet size against the archive, then writes the time series used by the website. The underlying [20-robot](../../docs/assets/e10-20.json) and [50-robot](../../docs/assets/e10-50.json) replays include three policies each. Serve the website with `python -m http.server 8000 --directory docs` and open [the replay](http://localhost:8000/#fleet).
