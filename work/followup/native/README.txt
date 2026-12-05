Native RWARE sighting experiment

run_native.py tests the utility of a coordinate message carrying a genuine
local shelf-request sighting. All four robots can explore, fetch, deliver
and return shelves. It leaves simulator initialization, motion, collision
resolution, requests, rewards and episode duration at the V8 configuration.
Its agents are scripted and see fine-grained native dictionary observations.
The experiment supplies no evidence for the V8 PPO model or privacy mechanism.

For three arms, public shelf indices partition the retrieval responsibilities
across four robots. This prevents all robots from chasing the same location by
design. Local encounter and receiving an informative location can both initiate
a retrieval. In every arm each robot has its own dictionary-patch observations,
own pose and carrying state, with static shared knowledge of goals and roads.
Moving to a request and remembering it relies on this robot's sightings and the
arm-specific radio. The globally observed request queue is available only to the
scorekeeper after actions are chosen. No control decision reads it.

The accurate-radio versus masked-radio comparison estimates a causal effect for
the fixed controller with this assignment rule. The unrestricted_local arm
shows what a different policy can achieve with local information. Every arm
has the same search, movement and shelf-return logic. The scrambled radio has
the same packet count and send times at a given state and uses a fixed random
derangement of rack coordinates independent of the request queue in each
episode. Different actions can lead to different later trajectories and packet
counts. The controller cannot decode the scramble. These arms use no DP.

Each reset chooses a new joint initial condition, including robot poses and
requested shelves, on one fixed warehouse layout. Each matched arm receives the
same initial state. Later queue replacements follow the simulator's original
event-driven RNG and can differ after trajectories diverge. The unit of
inference here is the independently seeded scenario for fixed scripted
controllers. The results do not generalize statistically to other controllers,
training seeds or layouts. Intervals are percentile bootstrap intervals over
whole paired scenarios. Each episode lasts exactly 500 steps.

To run with the original V8 YAML and RWARE 2.0.0, using its V8 environment
dependencies and a fresh output directory:

  python run_native.py --config path/to/icra_paper1_experiments/configs/base.yaml --output run
  python replay_mask.py run

protocol.json fixes the primary contrast, competing controls, seeds and sample
size. The manifest records the actual protocol, implementation and YAML hashes.
The CSV gives all episode-level outcomes. A compressed array per seed holds
all four agents' applied actions, queue-verified delivery events, sightings
generated and out-of-view reports received for every arm and step.

The replay is a supplementary process check. A copy of the live controller at
each step retains its entire history, including old peer reports, but temporarily
loses this step's reports. Disagreements count immediate changes to instructions
under identical histories and observations. A low rate can coexist with a
nonzero closed-loop effect because messages are retained for 32 steps. These
replays are not additional independent evaluation episodes.
