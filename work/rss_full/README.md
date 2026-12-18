# When do private peer reports help warehouse robots meet deadlines?

These studies extend the corrected four-robot warehouse experiments. All runs use
local CPUs. The [study plan](protocol.md) specifies the directional tests and
the [input lock](lock.json) records the software and source hashes. E6 has an
independent model, protocol and seed ranges. No physical fleet data enter these
simulations.

## Findings from 768 paired starts

The six studies cover **9,280 simulated shifts**. The largest RWARE gain
in the visibility experiment occurred with full peer visibility and weak local
sensing. The separate guided-aisle model supported the prediction that the
benefit depends on both information sources. The RWARE comparison between
visibility conditions remained uncertain.

| Study | Main observation | Interpretation |
|---|---|---|
| E4 | With full peer and weak local visibility, private accept-all met 592 of 3,593 deadlines versus 491 with masking. The gain was 2.81 percentage points [0.97, 4.65] and 1.75 deliveries per shift [0.83, 2.67]. | The interval supports a gain but includes effects below the two-point target. The interaction was +2.03 points [−0.50, 4.60]. Only the volume safeguard passed. |
| E5 | Masked service ranged from 20.76% to 75.54%. The largest observed private gain was 5.13 points at one arrival per 22 actions. | Both planned comparisons of intermediate loads with the extremes included zero. The peak location is uncertain. |
| E6 | Private reports met 498 additional deadlines across 58,137 due orders with weak cues and full label readability. The equally weighted gain across the four settings was 0.80 points [0.61, 0.98]. | All four planned criteria passed in the independent guided-aisle model. It uses its own policy, timing and sensor model. |
| E7 | Under private accept-all, one-step reservations eliminated 781 simultaneous duplicate target selections. Service changed by −0.73 points [−7.73, 6.42] versus unrestricted pooling. | The lock prevented duplicate choices by construction. Its deadline benefit remains unresolved. |
| E8 | At sender caps from 0.5 through 20, the fraction of truthful packets under accept-all rose from 25.31% to 91.56%. | All six simultaneous service intervals versus masking included zero. Packet accuracy includes blank symbols. |
| E9 | Pull used 7.58 broadcasts plus 10.27 queries per shift on average. Sender triggering used 7.98 broadcasts. Fixed schedules used eight. | All four deadline comparisons with fixed schedules included zero. Every policy reached a mean maximum sender charge of 4. |

Intervals above are simultaneous 95% intervals within the indicated study.
Only E6 met its complete set of planned criteria. The results support a
conditional value of peer information in simulation. They leave the advantage
of selective reading or active scheduling over simple controls unresolved.

[Full RWARE tables, including pointwise controls](tables.md) ·
[Guided-aisle results by fleet size and load](e6/README.md) ·
[Per-start RWARE data and primary estimates](data/)

## Evidence

| Study | Paired starts | Design |
|---|---:|---|
| E4 | 128 | Cross carrier and peer visibility at 25% and 100% with five receiver conditions |
| E5 | 64 | Cross four order arrival periods with four receivers |
| [E6](e6/README.md) | 384 | Guided-aisle simulation with 20 and 50 robots, queues, acceleration and turn delays |
| E7 | 64 | Assigned service, pooling and pooling with reservations, each with three report conditions |
| E8 | 64 | Compare two receivers at six sender privacy caps with clean and masked controls |
| [E9](active.md) | 64 | Public queries and sender triggers compared with two fixed schedules, uniform broadcasts and masking |

The outcome is the proportion of orders due within the shift that arrive on
time. Unserved due orders count as misses. Volume includes all orders completed
by shift end. RWARE uses elapsed actions. E6 uses simulated seconds and includes
station service. Study effects should be interpreted within each model.

### Interpreting the comparisons

In RWARE, a truthful or private report can put a rack into the dispatcher's
memory. Current local evidence takes precedence. The robot confirms the request
at pickup. E4 changes the probability of seeing rack labels. It preserves the
carrier's on-rack confirmation, the public radio catalog and obstacle sensing.
An obscured rack produces no observation. E6 uses a probabilistic advance cue
and an independent search policy. It tests whether the predicted pattern can
arise under another operating model.

RWARE policies use the same clock and random coins within each matched shift,
except for the explicit E9 transmission intervention. A sender's privacy bound
covers the randomized packet contents conditional on the modeled public inputs.
Visible motion, public order sectors, deadlines, scheduling information and the
E7 lock table can disclose other information. The E7 comparison uses the same
sector addressed radio for every assignment rule. Only rack choice changes.
One-step reservations have no modeled communication delay or price.

### Files and verification

Each RWARE report in `data/eN.json` contains aggregate counts, simultaneous
primary intervals, descriptive comparisons against masking and a SHA-256 digest
of its evidence file. Differences in service rates are percentage points.
Each `data/eN.jsonl.gz` contains one line per paired start. The line records
the seed, release period, source lock and all arms. For E5 the arm name gives
the release period. Jobs appear in generated release order. A completion of
−1 means unserved. Initial-state, workload and action hashes support replay
without storing full video or per-step positions.

Each slot record contains elapsed time, recipient index, earliest unexpired
sector ticket due by shift end (−1 for none), eligibility, admission and count
of distinct addressed locations before admission. E4 appends the counterfactual
masked target and policy target at that same state (−1 for no dispatch target).
Those target comparisons describe immediate choice. Later service belongs to
the whole policy. The radio's truthful symbols include blanks, so use the
separate positive-symbol counts when assessing accuracy on informative packets.

### Reproduce

Run from the repository root with Python 3.13.3 and preserve Git file bytes.
The scripts reuse the existing frozen notebook and trained dispatch counts.
Use the commands below after the corresponding study's archive is available.

```sh
python -m pip install -r work/rss_full/requirements.txt
python -B work/rss_full/study.py --check
python -B work/rss_full/analyze.py 4
python -B work/rss_full/replay.py 4 0 1
python -B work/rss_full/e6/verify.py
python -B work/rss_full/tables.py
```

The first check compares four disjoint development shifts against the prior
RWARE entry point. Analysis reconstructs the workload, verifies all per-order
deadlines and checks treatment invariants. Replay uses zero-based replicate
indices. Use 5, 7, 8 or 9 in place of 4 for the other RWARE studies.

To regenerate RWARE data, use a fresh checkout, move any existing `data/`
folder aside and run the commands below. A restart reuses only complete
checkpoints with matching input hashes. Analysis always reads the archived
data first when present.

```sh
python -B work/rss_full/study.py --workers 3
python -B work/rss_full/analyze.py
```

The RWARE scripts resample complete starts 10,000 times with the same draw
across all arms. They stratify by load except in E5, where every start covers
every load. Two-sided percentile intervals use Bonferroni adjustment within
each primary family. Intervals against masking outside these families are
exploratory. The independent E6 procedure weights all four fleet and demand
settings equally.
