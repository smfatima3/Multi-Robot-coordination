import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak

BASE=Path(__file__).resolve().parent
OUT=BASE.parent/"outputs/RSS_E1_report.pdf"
for name, file in (("Body","segoeui.ttf"),("Bold","segoeuib.ttf"),("Head","georgia.ttf")):
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/"+file))
pdfmetrics.registerFontFamily("Body",normal="Body",bold="Bold",italic="Body",boldItalic="Bold")
ink="#142B33"
teal="#006861"
muted="#48626B"
def style(name, font="Body", size=10, lead=15, color=ink, **kw):
    return ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,textColor=colors.HexColor(color),**kw)
body=style("Body",size=10,lead=15,spaceAfter=8)
small=style("Small",size=8.4,lead=12.2,color=muted,spaceAfter=7)
title=style("Title",font="Head",size=25.5,lead=30,spaceAfter=13)
section=style("Section",font="Bold",size=13,lead=17,color=teal,spaceBefore=8,spaceAfter=5)
th=style("TH",font="Bold",size=8.4,lead=11,color="#FFFFFF")
td=style("TD",size=9,lead=12)
story=[]
def para(s,st=body): story.append(Paragraph(s,st))
def sub(s): para(s,section)
def heading(s): para(s,title)
def note(s): para(s,small)
def tab(head,rows,widths):
    cells=[[Paragraph(str(x),th) for x in head]]+[[Paragraph(str(x),td) for x in line] for line in rows]
    t=Table(cells,colWidths=widths,hAlign="LEFT",repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#22444B")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F0F5F4"),colors.white]),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),7),
        ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),("LINEBELOW",(0,-1),(-1,-1),0.55,colors.HexColor("#9FB3B6"))]))
    story.extend([t,Spacer(1,7)])
def link(label,url): return f'<link href="{url}" color="{teal}"><u>{label}</u></link>'
def page(): story.append(PageBreak())
def frame(canvas,doc):
    w,h=letter
    canvas.setStrokeColor(colors.HexColor("#9CB2B5"));canvas.line(44,h-44,w-44,h-44)
    canvas.setFont("Bold",9);canvas.setFillColor(colors.HexColor(teal))
    canvas.drawString(44,h-34,"ROBOT COMMUNICATION   /   EXPERIMENT RECORD")
    canvas.setFont("Body",9);canvas.drawRightString(w-44,h-34,"29 November 2026")
    canvas.setStrokeColor(colors.HexColor("#C7D3D4"));canvas.line(44,42,w-44,42)
    canvas.setFillColor(colors.HexColor(muted));canvas.setFont("Body",8)
    canvas.drawString(44,28,"Layer-aware privacy allocation   •   RSS revision   •   Development pilot")
    canvas.drawRightString(w-44,28,str(doc.page))

doc=SimpleDocTemplate(str(OUT),pagesize=letter,leftMargin=44,rightMargin=44,topMargin=57,bottomMargin=55,
                      title="Peer-message diagnostic for the RSS revision",author="Experiment record")
summary=json.loads((BASE/"evidence/pilot/summary.json").read_text())
arms={r["arm"]:r for r in summary["arms"]}
heading("Do peer messages change warehouse decisions?")
para("At episode ε = 20, the V8 receiver admitted <b>zero private links in 72,000 eligible pair comparisons</b>. On the clean live trajectories, it admitted 26,408 links. Removing the clean peer input changed one greedy action in 48,000 robot decisions. None of the three short-trained policies delivered a shelf during evaluation.")
sub("Closed-loop evaluation")
para("Three independently trained policies each ran on eight matched initial warehouse states. Every condition ran for 500 steps per episode. The same-state action comparison evaluates live and masked actions on the states visited by the named arm.")
labels={"clean_live":"Clean · live","clean_masked":"Clean · masked","clean_shuffled":"Clean · shuffled","private_live":"Private · live","private_masked":"Private · masked","private_shuffled":"Private · shuffled","random":"Uniform random"}
rows=[]
for name,r in arms.items():
    rows.append([labels[name],str(r["deliveries"]),f'{r["throughput"]*1000:.3f}',
                 f'{r["edges"]:,}' if "edges" in r else "—",
                 f'{r["same_state_action_changes"]:,}' if "edges" in r else "—"])
tab(["Condition","Shelves","Shelves per<br/>1,000 steps","Links before<br/>intervention","Live vs. masked<br/>action changes"],rows,[126,56,97,109,124])
note("Each row comprises 24 episodes and 12,000 environment steps. Each model row has 72,000 unordered pair opportunities and 48,000 robot decisions. A masked actor receives zero peer input even if its receiver forms links. Shuffling preserves its graph at each visited state.")
sub("What the experiment establishes")
para("The private live, masked, and shuffled conditions produced identical actions throughout all 24 matched episodes. The clean policy failed the prespecified competence screen. Its zero delivery difference does not identify how much a competent policy could benefit from peers. A full allocator comparison would have no demonstrated communication benefit to explain.")
para("The two deliveries under uniform random actions came from two episodes. Replaying 23 complete trajectories, including both positive episodes, reproduced every queue change, reward and terminal step. A separate event-counter check routed a robot to a requested shelf using simulator state and delivered it in 18 steps.")

page();heading("Model, intervention and uncertainty")
sub("What was held fixed")
para("The supplied V8 hierarchical actor–critic has 83,430 parameters. Each actor encodes a summary of its own sensor patch and episode progress (8 inputs), four regions of the patch (12), and its own state (8). Each of the three MLPs emits 32 features. The actor receives all three own embeddings and the mean of the accepted peers’ individual messages. The critic pools clean features across robots during training.")
para("The experiment used RWARE 2.0.0, Gymnasium 1.4.0, and <b>rware-small-4ag-v2</b>. The 20 × 10 warehouse had four robots, request queue length four, sensor radius two, no built-in message bits, and a fixed 500-step horizon. The queue-slot IDs and the per-agent global rewards agreed on every rollout step. Each episode’s initial grid, robot poses, and requested shelves matched across all seven arms.")
sub("How masking and shuffling work")
para("Masking zeroes only the pooled peer features immediately before the actor. Clean own features, weights, threshold and checkpoint stay fixed. Shuffling keeps the adjacency mask and permutes other senders’ payloads independently for each receiver, excluding self. When every other sender is already included, permuting all of them preserves their mean. During closed-loop comparisons, different actions can produce different later states.")
para("Paired private arms reuse the standard-normal draws for each episode, step, layer, sender and dimension. Distinct seed streams govern PPO training, evaluation resets, privacy noise, shuffling and the random policy. The harness verifies checkpoint and source hashes and records the actual episode IDs.")
sub("How much the clean policies learned")
tab(["Training seed","Training shelves¹","Clean links","Clean action changes","Greedy evaluation behavior"],[
["6101","2","15,928","1","15,965 forward, 35 turn left"],
["6102","2","1,500","0","16,000 toggle load"],
["6103","6","8,980","0","16,000 forward"]],[76,84,77,107,168])
note("¹ Deliveries in the 64 completed stochastic training episodes per seed. Evaluation used greedy actions. Each seed ran 32,768 training environment steps, using eight parallel environments and 32 PPO updates. The full V8 target is two million steps per seed.")
para("All three clean live-minus-masked delivery effects were exactly zero. A seed-level t interval is uninformative when all observed differences coincide. The clean-minus-random difference was −0.167 shelves per 1,000 steps (descriptive 95% seed-level t interval −0.525 to +0.192). Three training seeds give little precision. Replayed private arms and nested episodes supply no extra independent training replicates.")

page();heading("Privacy scope and analytical check")
sub("What the sender guarantee covers")
para("Consider one robot’s released message transcript over a public 500-step clock. Compare replacement streams for that sender while fixing the other input streams and public schedule. Each layer clips the encoded message to Euclidean norm one, giving replacement sensitivity at most two. The ideal mechanism draws fresh independent isotropic Gaussian noise at each release. Motion, physical sensing, the training data and the actions driven by clean features lie outside this guarantee. Public experiment seeds serve reproducibility.")
para("The three per-release layer costs sum to ρ. At ε = 20, δ = 10⁻⁵, the uniform allocation gives ρ = 0.00986183775 per release and 4.93091888 per episode. Each layer’s noise standard deviation is 24.66588479. The base YAML’s 0.05 is a default; the diagnostic derives the release cost from the episode target before adding noise. " +link("zCDP composition and conversion","https://arxiv.org/abs/1605.02065")+".")
sub("Why the graph is predicted to disappear")
para("The receiver requires the mean of three cosines to exceed 0.9. Because no cosine exceeds one, all three must exceed 0.7 and at least one must exceed 0.9. Under zero-mean independent isotropic Gaussian messages, the probability for that necessary event is at most 3p(0.9)p(0.7)², where p is the spherical-cap tail in 32 dimensions.")
para("For the six clipped, whitened messages of an unordered pair, the squared mean shift is at most the total per-release ρ. Cauchy–Schwarz bounds the shifted probability by exp(ρ/2) times the square root of the zero-mean bound. Summing over six unordered pairs and 500 releases covers the whole episode without assuming independent timesteps.")
tab(["Configuration quantity","Recomputed from supplied V8 settings"],[
["Frontier episode ε","5, 10, 20 and 50 at δ = 10⁻⁵"],
["Largest per-release ρ","0.039604064 at ε = 50"],
["Zero-mean upper bound per pair-step","1.3018694 × 10⁻²³"],
["Private upper bound per pair-step","3.6803034 × 10⁻¹²"],
["Private upper bound per episode","1.105 × 10⁻⁸, rounded upwards"]],[249,263])
para("Both incomplete-beta and quadrature computations agreed with the supplied numerical artifact. The bound applies to the configured threshold, fresh messages, clipping and ideal noise, including unequal positive frontier allocations. The pilot exercised only uniform ε = 20. Zero observed private edges is consistent with the analytical bound. Twenty-four live episodes cannot measure a probability this small.")
note("The modeled payload is 96 float32 values, or 384 bytes per sender per release. Over 500 releases that is 192,000 bytes per sender before headers or replication. Timing in the evidence tables covers local batched inference. Network transport and physical control latency remain unmeasured.")

page();heading("Which CoRL findings carry forward?")
para("The prior paper used five robots collecting ten tasks on a 10 × 10 grid. It added noise to raw encoder inputs, used a 0.95 alignment threshold, and substituted the robot’s own individual embedding for an empty group. Its outcome was the final-training-window all-tasks-done rate. RSS V8 changes the observation model, release point, fallback, accountant, task and outcome. The historical grid results supply context for a new hypothesis.")
sub("Headline statistics can be recovered")
tab(["Noise σ","Fixed success","Adaptive success","Difference, pp","Welch p"],[
["0.1","0.72851","0.75480","+2.629","0.00256"],["1.0","0.68094","0.69434","+1.340","0.06995"]],[62,104,115,127,104])
para("Each cell above has eight training seeds. Values come from the adjacent exported seed means, rounded to six decimals. The historical archive contains all 11 Table 1 cells and supports seven Welch comparisons. The table generator used the population SD for the displayed spread and sample variance in the tests. These recomputations do not certify the old privacy budgets or reproduce training.")
sub("Three discrepancies matter for the revision")
para("<b>Privacy accounting.</b> Coordinates in [0,1] do not by themselves establish vector replacement sensitivity one. The legacy formula for the classical Gaussian mechanism was applied at ε values above its usual sufficient-theorem range. Reducing σ to one quarter can increase the affected layer’s Gaussian ρ by 16× on those releases. Matching a nominal σ or a time-averaged σ cannot certify equal transcript budgets. " +link("Gaussian calibration","https://proceedings.mlr.press/v80/balle18a.html")+".")
para("<b>Rule ablations.</b> Section 3 of the paper sets crowding at three robots. The adjacent adaptive script and archived ablation logs use four. The aggregation cell prints population SDs of 0.0001 and 0.0096 for deadline-only and crowding-only, while the paper quotes 0.003 and 0.013. Version and seed provenance must accompany any reused ablation number.")
para("<b>Robustness.</b> Table 2 reports attacked adaptive/fixed success of 0.759/0.717, a +4.2 pp advantage. The adjacent notebook’s ten-seed verification reports 0.7469/0.7531, or −0.625 pp. A separately labeled threshold-four rerun in the downloaded notebook also yields a slightly negative difference. None of these versions establishes the RSS receiver’s robustness.")
note("Evidence for the old paper is collected under evidence/historical in the ZIP. The RWARE pilot neither uses the old checkpoints nor inherits any of its per-step ε labels.")

page();heading("Benchmarks and remaining decisions")
para("The published RWARE release checked on 29 November 2026 was 2.0.0. Keeping that release and V8’s exact configuration makes a clean intervention possible. Recent communication models and alternate warehouse tasks address different questions; the table identifies the role each could serve. " +link("RWARE release history","https://pypi.org/project/rware/#history")+" · "+link("Official warehouse implementation","https://github.com/semitable/robotic-warehouse")+".")
tab(["Comparator or benchmark","Role and verification status"],[
[link("DPMAC · IJCAI 2023","https://www.ijcai.org/proceedings/2023/516"),"Closest private-sender comparison. The authors evaluated MPE tasks. Their code is available. A RWARE adapter and equal-episode privacy audit are outstanding."],
[link("MAPPO / IPPO · EPyMARL","https://github.com/uoe-agents/epymarl"),"Standard utility controls for centralized-critic and independent training. Match observations, reward and training steps for RWARE."],
[link("InfoHub","https://doi.org/10.1609/aaai.v40i25.39219")+" · "+link("VIL2C","https://doi.org/10.1609/aaai.v40i35.40234"),"2026 registered candidates for communication efficiency and latency. An explicit channel model is needed for a latency comparison."],
[link("GRDC","https://doi.org/10.1609/aaai.v40i35.40185")+" · "+link("ROCO","https://doi.org/10.1016/j.eswa.2025.129421"),"2026 registered candidates for graph- and role-based communication. Verify original behavior and observation access before scoring an adapter."],
[link("Implicit Consensus / COCOM","https://doi.org/10.1609/aaai.v39i22.34490"),"2025 registered communication candidate. Sharing a consensus representation and releasing a DP transcript have different threat models."],
[link("SMPE · ICML 2025","https://proceedings.mlr.press/v267/kontogiannis25a.html")+" · "+link("TA-RWARE","https://github.com/uoe-agents/task-assignment-robotic-warehouse"),"SMPE is a recent RWARE no-communication reference. TA-RWARE changes the action space and robot roles and could serve as a separate transfer study."]],[171,341])
sub("Decisions before making an RSS claim")
para("<b>Competent clean policy.</b> The replacement notebook targets eight fresh training seeds on CUDA and 32 paired episodes per seed and arm. V8 rounds two million training steps to 489 complete updates (2,002,944 steps). Evaluation runs on CPU. The full CUDA path remains unexecuted here. If full-budget policies also fail, investigate training and observation sufficiency on development seeds before a fresh confirmatory test.")
para("<b>Receiver and allocation.</b> A redesigned receiver needs a new held-out test. Compare a fixed alternative threshold or soft receiver against the density-matched shuffled control and isolate the privileged individual payload. Only a useful channel warrants single- and multi-layer calibration, retrained allocator comparisons or transfer tests.")
para("<b>Reporting.</b> Keep the same clean checkpoint and episode manifests for all joint-noise contrasts. Validate exact allocations and composed costs, select the grid reference on separate seeds, and report absolute effects for sparse deliveries. V8’s original grid, external methods, transfer and delay experiments have no new scores in this record.")
note("RSS 2027 permits preliminary empirical evidence at Stage 1. The five content pages and one reference page must carry the central hypothesis, methods and evidence. This internal report is an experiment record. "+link("Official RSS 2027 call","https://roboticsconference.org/information/cfp/")+".")
doc.build(story,onFirstPage=frame,onLaterPages=frame)
