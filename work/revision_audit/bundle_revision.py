"""Package frozen evidence and build its portable Colab verifier."""
import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"outputs"
HERE = Path(__file__).resolve().parent


def build_archive():
    patterns = [
        "outputs/RSS_Modal_full_evidence.zip","outputs/RSS_Modal_*.csv","outputs/RSS_Modal_results.txt",
        "outputs/RSS_four_robot_dispatch_pilot*","outputs/RSS_peer_message*","outputs/RSS_verified_tables.tex",
        "outputs/RSS_revision_audit.txt","outputs/RSS_coordination_evidence.zip","outputs/RSS_adaptive_allocation*",
        "work/receiver_payload_cpu/*.py","work/receiver_payload_cpu/*.json","work/receiver_payload_cpu/*.csv",
        "work/warehouse_colab_pilot/*.py","work/warehouse_colab_pilot/*.json","work/warehouse_colab_pilot/ownership/*.npz",
        "work/warehouse_colab_pilot/ownership/results.json","work/modal_job/inputs/*","work/modal_job/verify_evidence.py",
        "work/followup/peer_message_results.tex","work/followup/two_bay/protocol.json","work/followup/two_bay/run_probe.py",
        "work/followup/native/run_native.py","work/followup/native/protocol.json","work/followup/verification.json",
        "work/v8/icra_paper1_experiments/src/icra_privacy/*.py","work/v8/icra_paper1_experiments/configs/base.yaml",
        "work/v8/icra_paper1_experiments/configs/phase_b.yaml","work/review/*.py","work/review/*.json","work/verified_bound.json",
        "work/evidence/input_files.json","work/evidence/historical/*","work/adaptive_dispatch/two_order_results.csv",
        "work/adaptive_dispatch/two_order_receipt.json","work/revision_audit/*.py","work/revision_audit/*.json",
        "work/revision_audit/versions_benchmarks.txt","RSS_research_objective.txt",
    ]
    paths = {}
    for pattern in patterns:
        selected = [p for p in ROOT.glob(pattern) if p.is_file()]
        if not selected:
            raise FileNotFoundError(pattern)
        for p in selected:
            paths[p.relative_to(ROOT).as_posix()] = p
    paths["REPRODUCE.txt"] = HERE/"REPRODUCE.txt"
    paths["work/revision_audit/REPRODUCE.txt"] = HERE/"REPRODUCE.txt"
    manifest = {}
    archive_path = OUT/"RSS_revision_evidence.zip"
    partial = archive_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(partial,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,p in sorted(paths.items()):
            content = p.read_bytes()
            manifest[name] = {"bytes":len(content),"sha256":hashlib.sha256(content).hexdigest()}
            z.writestr(name,content)
        z.writestr("manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(partial) as z:
        assert z.testzip() is None and set(z.namelist()) == set(manifest) | {"manifest.json"}
        assert all(hashlib.sha256(z.read(n)).hexdigest() == v["sha256"] for n,v in manifest.items())
    partial.replace(archive_path)
    return hashlib.sha256(archive_path.read_bytes()).hexdigest()


def build_notebook(digest):
    intro = """# Warehouse communication replication

Open with a CPU runtime. The first cell accepts RSS_revision_evidence.zip and checks every file before displaying the pilot and fresh-cohort results. The second cell optionally replays the 116 new real-simulator episodes in a new temporary directory. The original fitted dispatch and controller are frozen. No GPU is needed."""
    check = '''import csv, hashlib, io, json, os, tempfile, zipfile
from pathlib import Path

expected_sha = "DIGEST"
artifact = Path(os.environ.get("RSS_EVIDENCE_ZIP","RSS_revision_evidence.zip"))
if not artifact.is_file():
    from google.colab import files
    uploaded = files.upload()
    match = [Path(n) for n,data in uploaded.items() if hashlib.sha256(data).hexdigest() == expected_sha]
    if len(match) != 1:
        raise ValueError("Select the matching RSS_revision_evidence.zip.")
    artifact = match[0]
assert hashlib.sha256(artifact.read_bytes()).hexdigest() == expected_sha
with zipfile.ZipFile(artifact) as z:
    manifest = json.loads(z.read("manifest.json"))
    assert z.testzip() is None and set(z.namelist()) == set(manifest) | {"manifest.json"}
    for name, item in manifest.items():
        data = z.read(name)
        assert len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"]
    data = json.loads(z.read("work/warehouse_colab_pilot/ownership/results.json"))
    with zipfile.ZipFile(io.BytesIO(z.read("outputs/RSS_four_robot_dispatch_pilot_evidence.zip"))) as pilot:
        baseline = json.loads(pilot.read("results.json"))
print("First pilot, 20 paired resets per arm")
for arm,row in baseline["arms"].items():
    print(f"  {arm:<22} {row['total']} deliveries")
for name,group in data["groups"].items():
    print(name, group["arm_totals"])
    for label,stat in group["contrasts"].items():
        print(f"  {label}: {stat['mean']:+.3f} deliveries per episode, 95% interval {stat['ci95']}")
print("All saved evidence hashes verified.")
'''.replace("DIGEST",digest)
    replay = '''REPLAY = False  # Set to True to simulate the ownership study again on CPU.
if REPLAY:
    import subprocess, sys
    from importlib.metadata import PackageNotFoundError, version
    pins = {"rware":"2.0.0","gymnasium":"1.4.0","networkx":"3.5","numpy":"2.3.0","PyYAML":"6.0.2"}
    def installed(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return None
    missing = [f"{p}=={v}" for p,v in pins.items() if installed(p) != v]
    if missing:
        subprocess.check_call([sys.executable,"-m","pip","install",*missing])
    dest = Path(tempfile.mkdtemp(prefix="rss-replay-"))
    needed = ["outputs/RSS_four_robot_dispatch_pilot.ipynb","outputs/RSS_four_robot_dispatch_pilot_evidence.zip",
              "work/warehouse_colab_pilot/ownership.py","work/warehouse_colab_pilot/ownership_protocol.json"]
    with zipfile.ZipFile(artifact) as z:
        for name in needed:
            path = dest/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(z.read(name))
    subprocess.check_call([sys.executable,"-u",str(dest/needed[2])],cwd=dest)
    reproduced = json.loads((dest/"work/warehouse_colab_pilot/ownership/results.json").read_bytes())
    assert reproduced["groups"] == data["groups"], "Replay differed from the recorded results."
    print("Fresh replay matched every paired outcome.",dest)
'''
    def cell(kind, text):
        out = dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind == "code":
            out.update(execution_count=None,outputs=[])
        return out
    notebook = dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"name":"python3","display_name":"Python 3"}},
                    cells=[cell("markdown",intro),cell("code",check),cell("code",replay)])
    (OUT/"RSS_revision_Colab.ipynb").write_text(json.dumps(notebook,indent=1),encoding="utf-8")


if __name__ == "__main__":
    digest = build_archive()
    build_notebook(digest)
    print("RSS_revision_evidence.zip",digest)
