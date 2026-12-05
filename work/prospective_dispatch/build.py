"""Build the standalone Colab entry point from the prospective study's frozen sources."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs"


def cell(kind,source):
    value=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=="code":
        value.update(execution_count=None,outputs=[])
    return value


def main():
    sources={k:(HERE/k).read_text(encoding="utf-8") for k in ("protocol.json","experiment.py")}
    # Embed canonical LF bytes so both native and notebook checks use identical identities.
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}
    study_id=hashlib.sha256((sources["experiment.py"]+sources["protocol.json"]).encode()).hexdigest()
    plan=json.loads(sources["protocol.json"])
    manifest=dict(study_id=study_id,source_sha256=hashes,plan=plan,
                  prepared_utc=datetime.now(timezone.utc).isoformat(),
                  heldout_seeds=list(range(plan["sample"]["first_seed"],plan["sample"]["first_seed"]+plan["sample"]["count"])))
    boot='''from pathlib import Path
import hashlib, importlib.metadata, json, os, subprocess, sys
study_root = Path(os.environ.get("RSS_DISPATCH_ROOT","/content/rss_prospective_dispatch"))
study_root.mkdir(parents=True, exist_ok=True)
sources = EMBEDDED_SOURCES
hashes = EMBEDDED_HASHES
for name, text in sources.items():
    payload = text.encode("utf-8")
    assert hashlib.sha256(payload).hexdigest() == hashes[name]
    p = study_root / name
    if p.exists() and p.read_bytes() != payload:
        raise ValueError(f"Existing {p} does not match the frozen protocol. Use a fresh study directory.")
    p.write_bytes(payload)
lock = EMBEDDED_MANIFEST
lockpath = study_root / "prospective_lock.json"
if lockpath.exists():
    assert json.loads(lockpath.read_bytes())["study_id"] == lock["study_id"]
lockpath.write_text(json.dumps(lock,indent=2),encoding="utf-8")
pins = {"rware":"2.0.0","gymnasium":"1.4.0","numpy":"2.3.0","scipy":"1.15.3"}
missing = []
for package, required in pins.items():
    try:
        installed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != required:
        missing.append(f"{package}=={required}")
if missing:
    subprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check",*missing])
print("Locked study",lock["study_id"],"|",len(lock["heldout_seeds"]),"paired test starts")
'''.replace("EMBEDDED_SOURCES",repr(sources)).replace("EMBEDDED_HASHES",repr(hashes)).replace("EMBEDDED_MANIFEST",repr(manifest))
    def simulate(mode):
        return f'''subprocess.run([sys.executable,"-u",str(study_root/"experiment.py"),"--mode","{mode}","--out",str(study_root/"runs")],check=True)
'''
    desc="""# When does a private shelf report change a delivery?

Use a **CPU runtime**. Running all cells executes the locked study and prepares a downloadable evidence ZIP. The first four starts are software checks and are excluded from all scientific estimates. The held-out study uses 768 fresh matched starts. If the runtime stays attached after an interruption, rerunning the cells checks the lock and reuses completed starts.

Each scenario contains one request. Success is delivery by step 34. Three scouts send at dispatch. The carrier uses the same receiver with an 80%-reliable local order label or with no advance label. The study passes only if both simultaneous private-minus-masked intervals meet the prespecified margin of 0.10 deliveries per episode. An exact-label arm checks consistency. See the locked protocol cell for all assumptions."""
    readout='''result = json.loads((study_root/"runs/heldout/results.json").read_bytes())
for condition in ("local80","peer_only","local_exact"):
    for arm in ("private","masked","clean","unrelated"):
        print(condition,arm,result["arms"][condition+"/"+arm])
    print("Private minus masked",result["comparisons"][condition+"/private-masked"])
print("Joint prediction passed:",result["both_pass"])
evidence = study_root/"runs/RSS_dispatch_heldout_evidence.zip"
print("Evidence archive:",evidence)
from IPython.display import FileLink, display
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(evidence))
else:
    display(FileLink(str(evidence)))
'''
    nb=dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},cells=[
        cell("markdown",desc),cell("markdown","## Freeze sources and check dependencies"),cell("code",boot),
        cell("markdown","## Integration check on disjoint starts"),cell("code",simulate("smoke")),
        cell("markdown","## Run the held-out predictions"),cell("code",simulate("heldout")),
        cell("markdown","## Read and export all outcomes"),cell("code",readout)])
    (OUT/"RSS_prospective_dispatch_Colab.ipynb").write_text(json.dumps(nb,indent=1),encoding="utf-8")
    (OUT/"RSS_prospective_dispatch_lock.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(study_id)


if __name__=="__main__":
    main()
