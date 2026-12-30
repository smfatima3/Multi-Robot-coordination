# When do private peer reports help warehouse robots meet delivery deadlines?

[Interactive warehouse replay and project page](https://smfatima3.github.io/Multi-Robot-coordination/) · [Original experiment results](outputs/rss_paper_notes/README.md) · [Industry questions and uses](outputs/rss_paper_notes/04_industry_questions_and_use.md) · [Video](docs/assets/warehouse-shift.mp4)

We test when a peer's private rack report changes the receiving robot's choice, whether the requested shelf reaches a picking station by its deadline, and what the other robots complete during the same shift. All reported fleet outcomes come from simulation.

## When should a robot keep its own reading?

[Replay four paired cases](https://smfatima3.github.io/Multi-Robot-coordination/#priority) · [E13 study, code and archives](work/rss_extension/e13/README.md) · [Seven policies](work/rss_extension/e13/tables.md) · [Graph comparison](work/rss_extension/e13/graph/README.md)

In 768 paired starts on two new RAWSim-O layouts, a receiver kept a successful local read and otherwise used an eligible private report. The fleet met **12,242 of 15,360 station deadlines**, 217 more than with reports masked and 57 more than with the original private receiver. The estimated benefit over a recency rule remained uncertain.

![Effect of using private reports by information available before dispatch](work/rss_extension/e13/effects.svg)

For orders without a local read whose assigned peer had a viewing opportunity, the gain over masking was **5.63 percentage points [3.96, 7.31]**. For orders with a local read, the net effect was **−0.78 points [−1.86, 0.28]**, inside the prespecified ±2-point margin. Remote decisions can still affect individual orders through fleet interactions. A separate test on two adapted graphs used fresh demand on previously studied layouts. Both studies met all four criteria independently. Sensing was simulated and each sender still used one private release.

## E12 · Can a past route predict the value of sharing?

[Explore a matched order](https://smfatima3.github.io/Multi-Robot-coordination/#trajectory) · [E12 results](work/rss_extension/e12/tables.md) · [Protocol, code and data](work/rss_extension/e12/README.md) · [External comparison](work/rss_extension/e12/graph/README.md)

Across two new RAWSim-O layouts the private-minus-masked effect on timely service was +6.63 points [+4.01, +9.26] with a peer opportunity and no local read, and −0.73 points [−2.77, +1.30] with a local read. These are simultaneous 95% intervals. The local interval extends below −2 points, so a negligible effect remains unconfirmed. The separate Lay2Graph-MAPD adaptation showed an all-order benefit of 2.44 percentage points across 10,240 requests. Both are simulations using analytical visibility models.

## New fleet experiments

[Replay the 20- and 50-robot simulations](https://smfatima3.github.io/Multi-Robot-coordination/#fleet) · [E9 revised through E11, data and reproduction](work/rss_extension/README.md) · [Route-based sensing pilot and benchmark checks](work/rss_extension/paths.md)

In adapted RAWSim-O, private access improved on-time station service by 8.87 percentage points [7.11, 10.70] with weak local cues and complete peer coverage, giving each fleet equal weight. The warehouse system reserves the true pod and the peer observations are synthetic. Changing transmission timing showed no consistent advantage in RWARE. A separate observer could often identify the requested rack from public motion. The new simulations measure item service at the station.

## Original four-robot and controlled experiments

| Question | Finding |
|---|---|
| When does a report help a carrier? | Across 768 paired single-order starts, the on-time gain was 36.5 percentage points with peer-only advance information and 2.1 points with an 80%-reliable carrier cue. |
| Does a corrected choice help that order? | Among 182 retrospectively selected decisions, the requested shelf reached a station within 100 actions in 175 replays with the report and 142 with it withheld. |
| Does a fleet meet more deadlines? | Across 384 held-out shifts, selective reading met 3,535/10,694 deadlines, versus 3,308 with masking and 3,557 with accept-all. The selective-minus-masked gain was 2.12 points (simultaneous 95% interval 0.68 to 3.50). |
| Does selective reading generalize? | On 64 starts with a new controller and layout, selective minus the local-information rule was −0.77 points (−3.16 to +1.76). All three deadline experiments fell short of their complete prespecified success criteria. |

![On-time deadline differences for four receiver comparisons](docs/assets/shift-deadlines.png)

## Explore the evidence

- [Corrected deadline results, all policies and transfer settings](outputs/rss_paper_notes/01_deadline_experiments.md)
- [Clean and private reports, assignment, controlled dispatch and continuous replays](outputs/rss_paper_notes/02_warehouse_communication.md)
- [Historical calibration, learned controllers and privacy diagnostics](outputs/rss_paper_notes/03_calibration_and_privacy.md)
- [Clock correction and matched rescoring](outputs/deadline_clock_revision/RSS_clock_correction.txt)
- [Downloadable evidence with original and corrected receipts, traces and hashes](outputs/deadline_clock_revision/RSS_deadline_three_experiments_evidence.zip)
- [Corrected experiment source](work/deadline_rss_v2/) · [Experiment inputs and historical study code](work/) · [Original CoRL experiment code and tables](historical/CoRL/)
- [Figure 1 PDF](docs/assets/receiver-information.pdf) · [Figure 2 PDF](docs/assets/shift-deadlines.pdf) · [Replay data](docs/assets/replay.json)

## Reproduce

Use a fresh Python 3.13 environment. The corrected study runs on CPU. The older PPO experiments have separate environment records and checkpoints in their evidence archives.

```sh
python -m pip install -r requirements-replay.txt
python -m unittest discover -s work/deadline_rss_v2 -p "test*.py"
python work/deadline_rss_v2/publish.py --verify outputs/deadline_clock_revision/RSS_deadline_three_experiments_evidence.zip
python tools/build_media.py
python -m http.server 8000 --directory docs
```

Open the local server in a browser. The replay uses the first original-layout moderate-load E2 start by seed, 2600000. It reconstructs all 500 recorded actions for masked, selective and accept-all arms, verifies the native events against their ledgers, and renders the video and figures. This one shift illustrates how the intervention works. The figures use all the specified held-out starts. [Full rerun instructions](work/deadline_rss_v2/reproduce.txt)

## Version and scope

The main results use the corrected elapsed-action clock in `work/deadline_rss_v2`. The earlier clock and its data remain available to audit the correction. A rack arriving at the simulator goal is one native shelf completion. Estimating changes to customer shipment deadlines requires site-specific picking, packing and outbound timing. [Industry application](outputs/rss_paper_notes/04_industry_questions_and_use.md)
