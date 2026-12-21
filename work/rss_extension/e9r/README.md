# E9R • Testing the cost of message timing

A receiver can ignore packets at no extra sender cost. Active communication
instead chooses whether to send a packet in a public time slot. We tested whether
that choice improves deadline attainment when each sender can release twice in a
500-action shift. See the [protocol](plan.md), [scheduling rules](../../rss_full/active.md),
[all contrasts and costs](tables.md) and [original E9 study](../../rss_full/tables.md).

The original study used a cap of 4. E9R adds three tighter caps, another
two-slot control that spends both releases early, a no-transmission baseline
and explicit query accounting. The receiver, demand generator and dispatch
model are unchanged. Every arm sees the same offered orders and initial
positions within each start. Sender timing is a deterministic function of the
public state. No arm uses sender truth to authorize a transmission.

**Result.** Across the four budgets, trigger lost 2.32 percentage points
of on-time service relative to the fixed 0/200 schedule (simultaneous 95%
interval −4.44 to −0.36). The other five primary intervals included zero.
Neither active policy met the criterion against all three fixed schedules.
Pull averaged 18.22 logical messages per shift including queries, compared
with eight for fixed. Trigger used 7.97 and spent both releases in 1,016 of
1,024 sender-shifts. The results give no reason to replace a fixed schedule
with either tested rule for general deadline improvement. This conclusion is
limited to public-geometry rules, the tested loads and the frozen controller.
See [cost accounting across both cohorts](costs.md).

## What counts as a read?

The original slot field `opened` records permission to read given a public
catalog and carrier state. It can be one when nobody transmitted. E9R reports
`potential_admissions` separately. An actual addressed read requires an
admitted receiver and at least one nonblank addressed symbol, whether accurate
or noisy. A blank packet still consumes one release. A logical message count
assigns one unit to each query and one to each broadcast. We do not measure
bytes, energy or propagation delays.

## Reproduction

From the repository root with Python 3.13.3, install the original frozen
environment and run the report. Assertions must remain enabled.

```sh
python -m pip install -r work/rss_full/requirements.txt
python -B work/rss_full/study.py --check
python -B work/rss_extension/e9r/run.py
python -B work/rss_extension/e9r/report.py
python -B work/rss_extension/e9r/costs.py
```

With the [archived data](paired.jsonl.gz) present, the runner verifies
inputs, checks masked versus silent action hashes on a development start,
audits the original study and replays its two active arms on its first start.
The report regenerates work orders, checks completion times, sender counts
and controls and reruns all six schedules on each of two starts at the
lowest and highest cap respectively. It also checks the silent control on
both. To simulate every shift, run in a fresh checkout after moving the
E9R archive outside this directory. Progress resumes from complete blocks
with matching input hashes.

The [lock](frozen.json) covers the design, runner and original analysis code,
including the original simulator manifest through its digest. The reporting
script is separate. Each line of the gzip archive is one matched start.
`events` stores time, broadcasting sender indices and query count.
`slots` stores time, receiver, focal order ID, eligibility, potential admission
and count of distinct addressed locations. Negative completion times mark
unserved requests. The analysis reports the digest of the archived input.
