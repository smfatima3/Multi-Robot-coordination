"""Archive the minimum parent inputs, complete replays and verified results."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "continuous_transfer"
OUT = ROOT / "outputs/RSS_rack_choice_conversion_evidence.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parent = json.loads((PARENT / "lock.json").read_bytes())
    files = {ROOT / p for p in parent["manifest"]["sources"]}
    files.update([PARENT / "analysis.json", PARENT / "lock.json"])
    files.update(p for p in (PARENT / "runs").rglob("*-private_need.npz"))
    files.update(p for p in (HERE / "runs").rglob("*") if p.is_file())
    files.update(HERE / n for n in ("collect.py", "replay.py", "audit.py", "summarize.py", "protocol.json",
                                    "lock.json", "reproduce.txt", "audit.txt", "analysis.json", "package.py"))
    files.add(ROOT / "outputs/RSS_rack_choice_conversion.txt")
    tmp = OUT.with_suffix(".tmp.zip")
    manifest = {}
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            manifest[name] = sha(data)
            archive.writestr(name, data)
        archive.writestr("SHA256.json", json.dumps(manifest, indent=2))
    with ZipFile(tmp) as archive, TemporaryDirectory(prefix="rack-conversion-") as dest:
        assert archive.testzip() is None
        assert all(sha(archive.read(k)) == v for k, v in manifest.items())
        archive.extractall(dest)
        for cmd in (["audit.py", "--split", "heldout"], ["summarize.py"]):
            subprocess.run([sys.executable, str(Path(dest) / "work/continuous_conversion" / cmd[0]), *cmd[1:]],
                           check=True)
        for name in ("outputs/RSS_rack_choice_conversion.txt", "work/continuous_conversion/analysis.json"):
            assert sha((Path(dest) / name).read_bytes()) == manifest[name]
    tmp.replace(OUT)
    print(f"Verified {len(manifest)} files, SHA256 {sha(OUT.read_bytes())}")


if __name__ == "__main__":
    main()
