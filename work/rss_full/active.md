# E9 public scheduling rules

Each sender may broadcast at most twice over elapsed actions 0, 100, 200,
300 and 400. The two periodic baselines use 0 and 200 (`fixed`) or 100 and
300 (`late`). Each scheduled release counts even when the packet is blank.

For each candidate rack in a peer's public catalog, its owner's sector must
have an outstanding ticket due by action 500 with enough remaining time for
the Manhattan approach distance, pickup and at least one loaded move.
This lower bound ignores turns, queues, interference and the actual station
distance. It does not identify the requested rack. All rules use the same
report encoder and receiver. The eligibility screen controls only transmission.

- **Pull.** Each owner requests one broadcast from the eligible peer covering
  the most qualifying locations in its sector. Ties favor the nearest such
  location and then the lowest sender index. A peer receiving several requests
  broadcasts once. Its encoded reply may concern a different owner.
- **Trigger.** Each peer with at least one qualifying location broadcasts
  independently. Both active rules exclude senders that have exhausted the cap.

Count logical unicast requests separately from broadcast packets. Request
counts are modeled overhead. No byte rate, energy or physical radio latency
is measured. A reduction in broadcasts can coincide with more total messages.

Given the public poses, tickets, sectors, map and prior release counts, request
timing and silence are deterministic. Neither rule uses the actual request
location, a private sighting or a packet value to schedule a release. For
per-packet randomized response parameter ε, the conditional message bound
per sender is at most 2ε. Report the realized number of releases as well as
the common cap. The public inputs and physical trajectories are outside this
guarantee. Comparisons with five fixed slots require separate accounting for
per-packet noise and the total bound.
