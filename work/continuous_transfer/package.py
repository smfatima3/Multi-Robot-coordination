"""Bundle the locked inputs, complete traces, audits and paper outputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUTS = ROOT / "outputs"


def main():
    lock = json.loads((HERE / "lock.json").read_bytes())
    results = json.loads((HERE / "analysis.json").read_bytes())
    assert results["source_key"] == lock["source_key"]
    inventory = results["inventory_sha256"]
    assert len(inventory) == 896
    files = [ROOT / name for name in lock["manifest"]["sources"]]
    files.extend(HERE / name for name in ["lock.json", "analyse.py", "analysis.json", "audit.py",
                                         "audit.txt", "package.py", "reproduce.txt"])
    files.extend(OUTPUTS / name for name in ["RSS_continuous_transfer_results.txt", "RSS_continuous_transfer_table.tex",
                                             "RSS_extended_abstract_evidence.txt", "RSS_revision_audit.txt",
                                             "RSS_prospective_dispatch_results.txt", "RSS_privacy_diagnosis.txt"])
    heldout = sorted((HERE / "runs/heldout").rglob("*.npz"))
    smoke = sorted((HERE / "runs/smoke").rglob("*.npz"))
    assert len(heldout) == 896 and len(smoke) == 14
    files += heldout + smoke
    names = {}
    dest = OUTPUTS / "RSS_continuous_transfer_evidence.zip"
    tmp = dest.with_suffix(".tmp.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for file in files:
            name = file.relative_to(ROOT).as_posix()
            data = file.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if name in lock["manifest"]["sources"]:
                assert digest == lock["manifest"]["sources"][name]
            if file in heldout:
                assert digest == inventory[file.relative_to(HERE).as_posix()]
            assert name not in names
            names[name] = digest
            archive.writestr(name, data)
        archive.writestr("SHA256.json", json.dumps(names, indent=2))
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("SHA256.json"))
        assert set(archive.namelist()) == set(manifest) | {"SHA256.json"}
        for name, digest in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        with TemporaryDirectory(prefix="rss-warehouse-analysis-") as workspace:
            archive.extractall(workspace)
            check = Path(workspace)
            subprocess.run([sys.executable, str(check / "work/continuous_transfer/analyse.py")], check=True)
            for filename in ("work/continuous_transfer/analysis.json", "outputs/RSS_continuous_transfer_results.txt",
                             "outputs/RSS_continuous_transfer_table.tex"):
                assert hashlib.sha256((check / filename).read_bytes()).hexdigest() == manifest[filename]
    tmp.replace(dest)
    print(f"{len(names)} files verified; {dest.name}; SHA-256 {hashlib.sha256(dest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
