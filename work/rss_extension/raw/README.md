# Two-address rack verification in RAWSim-O

[Design and hypotheses](design.md) · [E10 results](e10.md) · [E11 observer results](e11.md) · [Archive](paired.jsonl.gz) · [Technical pilots](pilots.json)

## What the simulator does

[RAWSim-O v1.0.14](https://github.com/merschformann/RAWSim-O/releases/tag/v1.0.14)
provides the layout, one-way routing, FAR path planner, vehicle motion,
turns, collision handling, station queues, order management and item-service
events. [The original model](https://doi.org/10.23773/2018_8) was published
in 2018. The upstream simulation is MIT licensed. The build downloads the
source archive into memory, extracts the required libraries from commit
`3f056ba7ea418c119afcc315cd5d476a66a7a396` and keeps the upstream license in
the build directory. This repository contains our experiment adapter and data.

[Trial.cs](Trial.cs) assigns the same two orders to each carrier in all
matched conditions. A release-time decision function chooses a candidate
from two symbols. The two locations are disjoint from every other order's
pair. The warehouse system reserves the true pod internally. If the first
address is wrong, the unladen robot travels from there to the other address.
No penalty constant is added. The code inserts a native move at extract
task assignment, records arrival at native move completion and leaves
routing and station service to RAWSim-O. The stock controller is available
for pilot checks. The simulation is an adapted benchmark with controlled
information, two demand waves and synthetic peer scans. It does not reproduce
a production warehouse or evaluate camera perception.

## Replay and validation

From the repository root with Python 3.13.3 and NumPy 2.3.0, the following
commands calculate results using only the small archived observations.
Leave Python assertions enabled. The two analyses share [paired resampling](audit.py).

```sh
python -B work/rss_extension/raw/e10.py
python -B work/rss_extension/raw/validate.py
python -B work/rss_extension/raw/e11.py
python -B work/rss_extension/raw/check_observer.py
```

For native simulation use a scratch directory outside version control.
With a .NET 10 SDK installed, start at the build command. On Windows x64 the
optional first command instead extracts the exact runtime and compiler used
in this study into a **new** scratch directory. It installs nothing globally.

```sh
python -B work/rss_extension/raw/prepare_windows.py scratch
python -B work/rss_extension/raw/build.py scratch
python -B work/rss_extension/raw/pilot.py scratch
python -B work/rss_extension/raw/run.py scratch replay
python -B work/rss_extension/raw/trace.py scratch scratch/replays
```

The pilot compares stock allocation with the assigned controller at two development
seeds and checks exact masked repetition. Its stock row is an engineering check
without the verification intervention. Pilot counts are excluded from all intervals.
The replay command checks complete uncompressed records on the first two held-out starts
per fleet, including all ten treatments. The trace exporter reproduces the first
start of each fleet and checks the entire recorded event log and all saved positions
before exporting one-second trajectories for the website. No trajectory is interpolated
for numerical scoring.

To regenerate every shift, use a fresh checkout and move the existing
`paired.jsonl.gz` outside the study directory. Run
`python -B work/rss_extension/raw/run.py scratch run --workers 3`, then repeat the
analysis commands. Completed checkpoints can be resumed only with the same input
digest. The exact engine, adapter, design and runner are recorded in
[protocol.json](protocol.json). The code and plan were frozen locally after
technical pilots. This is not a third-party preregistration. The archive digest
in both reports binds them to the same input.

## Archive schema

Each gzip line is a JSON object with seed, fleet size, input lock, starting
robot state, pod and station coordinates, and ten rows keyed by treatment.
Labels l50 and l80 are cue accuracy percentages. The p25 and p100 labels are
peer coverage percentages. Masking is reused across both coverage settings.
Initial pods and stations are triples of ID, x and y. Coordinates are in cm.
After the initial robot state the archive stores 20 sampled frames at five-second
intervals through 100 seconds. Robot records are ID, x, y and carried pod ID.
E11 receives only XY coordinates and the two possible locations for each carrier.

Order records use the following zero-based fields. Missing timestamps and
blank radio symbols are −1. A masked radio symbol is withheld, irrespective of
what the sender sampled.

| Indices | Fields |
|---|---|
| 0–4 | Order index, carrier ID, sender ID, candidate 0 pod ID, candidate 1 pod ID |
| 5–9 | True index, cue, scan before noise, received symbol, planned first address index |
| 10–12 | Release, due time, first dispatch |
| 13–15 | Correct pod pickup, native item service, native order close |
| 16–17 | Serving station ID, number of extract attempts |
| 18–19 | First selected address reached, correct pod at station |

Time stamps refer to the end of the one-second update that observed the
event. Deadlines are integers and service exactly at the deadline counts.
The native fixed-order import omits due times. The adapter sets them from
an independent schedule and verifies them before the first update. Item
service and order closing are distinct native events, with separate counts.
A single-line order can reach the station without its item being handled
before the deadline.
