import ast
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parent
study=root/"followup"
out=root.parent/"outputs"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

nb=json.loads((root/"diagnostic/RSS_E1.ipynb").read_text(encoding="utf8"))
nb["cells"][0]["source"]=["# Colab experiments for the RSS coordination question\n\n",
    "The original E1 protocol below is Experiment 1. One optional final cell adds Experiment 2, training matched policies without peer messages. For the GPU inputs, use the original ICRA_experimentation_v8.zip and RSS_E1_evidence.zip. Experiment 2 also needs RSS_coordination_evidence.zip.\n\n"]+nb["cells"][0]["source"][1:]
def cell(kind,txt,uid):
    result={"id":uid,"cell_type":kind,"metadata":{},"source":txt.splitlines(keepends=True)}
    if kind=="code":
        result.update(outputs=[],execution_count=None)
        ast.parse(txt)
    return result
nb["cells"].append(cell("markdown","""## Experiment 2 · Train a matched no-peer control

Inspect all eight full-budget E1 seeds first. If E1 fails to establish clean competence, stop and investigate on development seeds. If investigating whether the learned team benefits beyond a policy that can adapt to silence, train the no-peer control on the same eight seeds, and compare it to E1 clean/live on the same 32 resets per seed. All dimensions, training schedules and actor/critic inputs other than the pooled peer contribution match. Seed IDs pair the initial RNG setup. Trajectories can diverge during training.

The next cell is opt-in. Run it on a GPU with the verified, completed E1 evidence restored in this kernel. Set CONTROL_SEEDS to the seeds you want to finish in this session. Each seed produces a separate ZIP; save it to persistent storage. A new session can restore E1 from its full snapshot and run just the remaining control seeds. For the final comparison, average the 32 paired differences within each seed and report the mean across eight training seeds with a seed-level interval. This second comparison estimates the value of equipping the actor with peers during learning as well as deployment.""","e2-description"))
script_hash=sha(study/"no_peer_control.py")
code='''RUN_NO_PEER = False
CONTROL_SEEDS = [6201, 6202, 6203, 6204, 6205, 6206, 6207, 6208]
FOLLOWUP_ZIP = None       # explicit path if mounted with a different name
if RUN_NO_PEER:
    if PROFILE != "full":
        raise ValueError("The scientific comparison requires the full profile.")
    if not CONTROL_SEEDS or len(set(CONTROL_SEEDS))!=len(CONTROL_SEEDS) or not set(CONTROL_SEEDS)<=set(spec["training_seeds"]):
        raise ValueError("Select a unique subset of the eight full-profile training seeds.")
    for seed in spec["training_seeds"]:
        verified_seed(seed)
    summary_file = evidence/"full/summary.json"
    if not summary_file.is_file():
        raise ValueError("Complete the E1 full summary before starting the matched comparison.")
    arm_rows = {r["arm"]:r for r in read_json(summary_file)["arms"]}
    if arm_rows["clean_live"]["deliveries"]<=0 or arm_rows["clean_live"]["throughput"]<=arm_rows["random"]["throughput"]:
        raise RuntimeError("E1 clean competence screen failed. Inspect all seeds before interpreting delivery effects.")
    if arm_rows["private_live"]["edges"]:
        raise RuntimeError("The private gate admitted a link. Audit the implementation before proceeding.")
    follow = resolve_upload(FOLLOWUP_ZIP,"RSS_coordination_evidence.zip")
    batch = Path(tempfile.mkdtemp(prefix="rss_no_peer_",dir=snapshot.parent))
    runner = batch/"no_peer_control.py"
    with zipfile.ZipFile(follow) as z:
        runner.write_bytes(z.read("no_peer_control.py"))
    if sha(runner)!="RUNNER_DIGEST":
        raise ValueError("Unexpected no-peer runner digest.")
    for seed in CONTROL_SEEDS:
        path=batch/"full"/str(seed)
        try:
            subprocess.run([sys.executable,"-B",str(runner),"--archive",str(V8),"--root",str(root),
                           "--harness",str(harness),"--reference",str(evidence),"--out",str(batch),"--seed",str(seed)],check=True)
        finally:
            if path.is_dir():
                archive_name=str(batch/f"no_peer_seed_{seed}")
                shutil.make_archive(archive_name,"zip",root_dir=path)
                print("Save this seed archive",archive_name+".zip",flush=True)
else:
    print("Experiment 2 is disabled. Inspect the E1 outcomes before enabling it.")
'''.replace("RUNNER_DIGEST",script_hash)
nb["cells"].append(cell("code",code,"e2-run"))
for c in nb["cells"]:
    if c["cell_type"]=="code":ast.parse("".join(c["source"]))
notebook=out/"RSS_coordination_Colab.ipynb"
notebook.write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding="utf8")
shutil.copyfile(study/"peer_effect_figure.pdf",out/"RSS_peer_message_figure.pdf")
verify=json.loads((study/"verification.json").read_text())
assert verify["native"]["all_trace_episodes_checked"]==128
lr=json.loads((study/"learned/results.json").read_text())
assert lr["unique_real_rollouts"]==48 and len(lr["rows"])==10
assert lr["source_sha256"]==sha(study/"learned/run.py")
assert lr["two_bay_source_sha256"]==sha(study/"two_bay/run_probe.py")
with (study/"learned/training.csv").open() as f:
    saved=list(csv.DictReader(f))
assert len(saved)==10
checkpoint_hashes={sha(p) for p in (study/"learned/checkpoints").glob("*.pt")}
assert checkpoint_hashes=={r["checkpoint_sha256"] for r in saved}
inputs=json.loads((root/"evidence/input_files.json").read_text())
members={p.relative_to(study).as_posix():p for p in study.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name!="figure_preview.png"}
members[notebook.name]=notebook
members["sources/base.yaml"]=root/"v8/icra_paper1_experiments/configs/base.yaml"
members["sources/no_peer_smoke_check.json"]=root/"no_peer_check/smoke/6101/verified.json"
members["sources/previous_input_files.json"]=root/"evidence/input_files.json"
manifest={name:sha(p) for name,p in sorted(members.items())}
zip_path=out/"RSS_coordination_evidence.zip"
with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for name,p in sorted(members.items()):
        z.write(p,name)
    z.writestr("SHA256SUMS.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
print("Archive verification passed",len(members),zip_path.stat().st_size)
