"""Package and verify the corrected deadline study and the original clock evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from runner import HERE, ROOT, inputs


OUTPUT = ROOT / "outputs" / "deadline_clock_revision"
ARCHIVE = OUTPUT / "RSS_deadline_three_experiments_evidence.zip"
OLD = HERE.parent / "deadline_rss"
SPLITS = ("train", "validation", "competence", "e1", "e2", "e3")
CORE = ("source.json", "model.json", "lock.json", "analysis.json", "audit.json")
TOOLS = ("remote.py", "test_gates.py", "test_sim.py", "audit.py", "paper_report.py",
         "clock_forensics.py", "physics_audit.py", "matched_clock.py", "correction_report.py",
         "older_windows_audit.py", "reproduce.txt", "publish.py")
AUDITS = ("clock_forensics.json", "physics_deadline_rss.json", "physics_deadline_rss_v2.json",
          "matched_clock.json", "older_windows_audit.json", "modal_receipt.json")
REPORTS = ("RSS_deadline_three_experiments.txt", "RSS_deadline_three_experiments.tex",
           "RSS_title_and_abstract.txt", "RSS_clock_correction.txt")
EARLIER_EVIDENCE = ("RSS_prospective_dispatch_evidence.zip", "RSS_rack_choice_conversion_evidence.zip")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def locked_files(study):
    source = json.loads((study / "source.json").read_bytes())
    lock = json.loads((study / "lock.json").read_bytes())
    encoded = json.dumps(source["files"], sort_keys=True, separators=(",", ":")).encode()
    assert digest(encoded) == source["key"] == lock["sources"], study
    for name, checksum in source["files"].items():
        path = ROOT / name
        assert digest(path.read_bytes()) == checksum, path
        yield path


def study_files(study):
    yield from locked_files(study)
    yield from (study / name for name in CORE)
    lock = json.loads((study / "lock.json").read_bytes())
    for split in SPLITS:
        receipts = sorted((study / "runs" / split).glob("*.json"))
        if split in ("train", "validation"):
            expected = 96
        elif split == "competence":
            expected = 32
        else:
            expected = lock["design"]["n_" + split] * (8 if split == "e3" else 2)
        assert len(receipts) == expected, (study, split, len(receipts), expected)
        for row in receipts:
            receipt = json.loads(row.read_bytes())
            evidence = study / "traces" / split / (row.stem + ".json.gz")
            assert digest(evidence.read_bytes()) == receipt["evidence_sha256"], evidence
            yield row
            yield evidence


def verify(path):
    with ZipFile(path) as archive:
        hashes = json.loads(archive.read("SHA256.json"))
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert set(names) == set(hashes) | {"SHA256.json"}
        for name, checksum in hashes.items():
            assert digest(archive.read(name)) == checksum, name
    return len(hashes)


def copy_simulation_inputs(destination):
    sources = [ROOT / name for name in inputs()]
    sources.extend(HERE / name for name in ("remote.py", "test_gates.py", "test_sim.py", "audit.py",
                                             "paper_report.py", "physics_audit.py"))
    destination.mkdir(parents=True, exist_ok=False)
    for src in sources:
        out = destination / src.relative_to(ROOT)
        out.parent.mkdir(exist_ok=True, parents=True)
        copyfile(src, out)
    print("Simulation inputs copied to", destination.resolve())


def package():
    paths = set(study_files(HERE)) | set(study_files(OLD))
    paths.update(HERE / name for name in TOOLS + AUDITS)
    paths.update(ROOT / "outputs" / name for name in EARLIER_EVIDENCE)
    paths.update(OUTPUT / name for name in REPORTS)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    hashes = {}
    with NamedTemporaryFile(suffix=".zip", dir=OUTPUT, delete=False) as file:
        temp_path = Path(file.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            for path in sorted(paths):
                name = path.relative_to(ROOT).as_posix()
                payload = path.read_bytes()
                hashes[name] = digest(payload)
                archive.writestr(name, payload, compress_type=ZIP_STORED if path.suffix in (".gz", ".zip") else ZIP_DEFLATED)
            archive.writestr("SHA256.json", json.dumps(hashes, sort_keys=True), compress_type=ZIP_DEFLATED)
        count = verify(temp_path)
        temp_path.replace(ARCHIVE)
    finally:
        temp_path.unlink(missing_ok=True)
    print(count, "verified archive entries;", ARCHIVE.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", type=Path, metavar="ZIP")
    action.add_argument("--simulation-inputs", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    if args.verify:
        print(verify(args.verify), "verified archive entries")
    elif args.simulation_inputs:
        copy_simulation_inputs(args.simulation_inputs)
    else:
        package()
