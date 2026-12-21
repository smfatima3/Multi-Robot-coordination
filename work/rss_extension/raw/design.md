# E10 and E11 | Design recorded after development and before held-out simulation

Question for E10. When does privately sharing an inventory observation change
timely rack service? The motivating case is a pending verification of which
of two locations holds a requested item. This is a controlled simulation
intervention. The WMS knows and reserves the true pod for inventory accounting.
The receiver gets only a local symbol and a peer symbol. We measure the cost
of the robot checking one address before fetching the reserved pod. We make
no claim of autonomous sensing, a blind WMS or robustness to arbitrary
candidate lists. E11 uses the same runs to assess one observer of public motion.

## Design

Run RAWSim-O v1.0.14 with native FAR routing, acceleration, turns, four picking
stations, native queue and item handling. Keep the default 8 by 6 aisle layout
at 20 and 50 robots. The offered workload scales with the fleet. Treat fleet
size and workload as a joint operating condition. Two single-line orders per
robot arrive in waves at 0 and 150 simulated seconds. Deadlines are 120 seconds
after release. End at 300 seconds. Every order is due. No replacements.

Derive separate seeds for layout, engine, pairs, labels and radio from each
start ID using SHA-256, retaining 31 bits per stream. Each start has four disjoint pods per robot,
two per order sampled without replacement. Place one unit in one of the two
candidate pods by a fair coin. Reserve the true pod internally so stock stays
consistent. Cue accuracy is 50% or 80%. At each release a designated peer
(next robot by sorted ID with wraparound) has a correct inventory scan with
probability 25% or 100%, and a blank otherwise. These synthetic scans model
a cached inventory record. They are independent of line of sight and motion.
All treatments use coupled exogenous random draws. These choices mirror the
weak/strong local and limited/full peer contrasts of E6, changing the weak cue
to chance for a binary choice.

Compare masking, clean and private messages with identical release times,
assignments and decision rules. Use a nonblank message in preference to the
cue, otherwise use the cue. A private packet applies ternary randomized
response with epsilon 2, including on a blank observation. The sender sends
twice, so the conditional message bound per shift is 4. Motion and warehouse
records are outside this bound. Masked runs generate a private packet but
withhold its content from the receiver. The stored symbol is the masked value.
They are invariant to peer coverage, so reuse one masked run for each cue.
At full coverage both clean arms should yield identical behavior. Repeat them
as an implementation check. No extra release on retries.

RAWSim-O's workload reader preserves release times. Attach the externally
defined deadlines before dispatch. The assigned robot first travels to
its chosen address. A failed check requires a second unladen path to the
other address. Both use native movement states. The WMS handles all
reservations and no other order uses either candidate. Observe visits,
pickups, arrival at the station, item service and native order closing.
Use integer seconds, recording each event by the end of its one-second
update interval. Score service by the deadline inclusively using the
native ItemPicked event. This is the first station action serving the item
after arrival. Also report correct-pod station arrivals and separately closed
orders. Unserved requests count as misses even if no assignment took place.

## Scope and sample

Development seeds 9981020 and 9981050 include unmodified balanced assignment
checks and replay. Exclude all pilots. Freeze 32 new starts at each fleet
size using 5800000 + 1000 times fleet size + index 0 through 31. Ten shifts
per start. No conditional sampling, training, peeking or extensions. This
is a fixed simulation budget. Report uncertainty even if it is large.
For the project replay use index 0 of each fleet size regardless of outcome.
If a run fails an integrity check, investigate, disclose and rerun impacted
comparisons before reporting results.

## E10 decision criteria

B is private minus masked service in percentage points of all due orders.
Average the two fleet-specific estimates equally. Test five contrasts in
one simultaneous 95% family. Reference is 50% local accuracy and 100% scan
coverage. The reference B should exceed two percentage points. It should
be larger than B under 80% local accuracy at full coverage, and larger than
B under 25% coverage at 50% accuracy. Test the full interaction separately
as B(50,100) − B(80,100) − B(50,25) + B(80,25) above zero. Require also
that the reference service volume change exceeds −0.1 per robot per shift.
The margins are research targets without facility calibration. Use lower
endpoints in each case. Do not infer an interaction from separate main effects.
Report all per-fleet effects, including clean controls, visit accuracy,
arrivals, order closes and reference order transitions as descriptive diagnostics.
Include team-level interference. A change in one order does not identify a
causal mediation effect for that robot.

## E11 observer

Evaluate all first-wave requests using E10's paired starts. Never give the
observer pod IDs carried, events, true rack, cue, task state, future frames
or the other test arms. Provide the carrier index and the two candidate
coordinates. Compare three fixed guesses against the hidden binary address.
A prior-only guess has expected score 0.5. A packet-only guess follows the
private symbol, scoring a blank as 0.5. A motion-only guess chooses the
candidate with the smaller minimum squared distance from the carrier's
sampled XY path at t=0,5,...,100 seconds, scoring ties as 0.5. Report 25
and 50 seconds descriptively. Include incorrect first visits. Coordinates
are rounded to centimetres. This is an observation of simulated motion,
not a test of a formal privacy bound on the physical system.

Use four simultaneous 95% contrasts in the weak-local, full-coverage
setting. Test whether private motion beats chance, whether motion during
masked operation beats chance, whether private motion beats the private
packet alone, and whether private motion is more informative than masked
motion. Use lower endpoints above zero. Define comparison directions before
inspection. Report per-fleet results, reliable local and limited peer cases,
and masked and clean motion separately. E11 reuses the E10 starts and
does not create an independent replication.

Both studies use 20,000 shared paired bootstrap samples over starts within
fleet size, RNG seed 5819123. Use two-sided percentile intervals at tails
0.025 divided by the size of the respective primary family. Pointwise
intervals are exploratory. All conclusions are conditional on the simulator,
specified packet model, public information and observer.
