import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from importlib.metadata import distribution
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

work=Path(__file__).resolve().parent
outputs=work.parent/"outputs"
evidence=work/"evidence"
def digest(data):
    return hashlib.sha256(data).hexdigest()
def collect_deps():
    queue="torch rware gymnasium numpy scipy pandas PyYAML matplotlib pytest".split()
    packages={}
    while queue:
        name=canonicalize_name(queue.pop())
        if name in packages:
            continue
        dist=distribution(name)
        packages[name]=dist.version
        for spec in map(Requirement,dist.requires or []):
            if spec.marker is None or spec.marker.evaluate({"extra":""}):
                queue.append(spec.name)
    return packages
deps=collect_deps()
(evidence/"dependency-versions.txt").write_text("\n".join(f"{k}=={v}" for k,v in sorted(deps.items()))+"\n")
inputs=[Path("C:/Users/Dark/Downloads")/n for n in
        ("ICRA_RQ1_ordered_v8.ipynb","ICRA_experimentation_v8.zip","Paper1_RSS_review.zip")]
inputs.append(Path("C:/Users/Dark/Documents/three-tier/phd_1/paper_1.pdf"))
provenance={p.name:{"bytes":p.stat().st_size,"sha256":digest(p.read_bytes())} for p in inputs}
(evidence/"input_files.json").write_text(json.dumps(provenance,indent=2))
files={}
for folder in (evidence,work/"diagnostic"):
    for p in folder.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(work).as_posix()]=p
for key,src in {"check_edge_bound.py":"review/check_edge_bound.py",
                "review_analytical_bound.json":"review/analytical_bound.json",
                "recomputed_bound.json":"verified_bound.json","v8_tests.txt":"pytest.txt",
                "collection_domain.json":"v8/icra_paper1_experiments/results/audit/calibration_design.json",
                "gpu_preflight.txt":"gpu_preflight.txt"}.items():
    files["verification/"+key]=work/src
files["README.txt"]=work/"evidence_guide.txt"
files["RSS_E1_report.pdf"]=outputs/"RSS_E1_report.pdf"
nb=work/"diagnostic/RSS_E1.ipynb"
shutil.copyfile(nb,outputs/"RSS_E1.ipynb")
cells=json.loads(nb.read_text(encoding="utf-8"))["cells"]
expected={}
for c in cells:
    if c["cell_type"]=="code":
        tree=ast.parse("".join(c["source"]))
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(getattr(t,"id","")=="expected_scripts" for t in node.targets):
                expected=ast.literal_eval(node.value)
assert len(expected)==6
archive=outputs/"RSS_E1_evidence.zip"
manifest={name:digest(p.read_bytes()) for name,p in sorted(files.items())}
for key,sha in expected.items():
    assert manifest[f"diagnostic/{key}"]==sha
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for name,p in sorted(files.items()):
        z.write(p,name)
    z.writestr("SHA256SUMS.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(manifest)|{"SHA256SUMS.json"}
    assert all(digest(z.read(k))==v for k,v in manifest.items())
    assert len([p for p in manifest if p.endswith(".npz")])==21
    assert len([p for p in manifest if p.endswith("/train/checkpoint.pt")])==3
print("verified",len(manifest),"members, plus manifest,",archive.stat().st_size,"bytes")
