"""Package the complete study traces, provenance, independent audit, and paper tables."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from runner import HERE, ROOT, inputs


def main():
    archive_path=ROOT/"outputs/RSS_deadline_three_experiments_evidence.zip"
    source=inputs()
    files=[ROOT/n for n in source]
    files.extend(HERE/n for n in ("remote.py","test_gates.py","test_sim.py","source.json","model.json","lock.json",
                                  "analysis.json","audit.py","audit.json","reproduce.txt","publish.py","paper_report.py","modal_receipt.json"))
    files.extend(ROOT/"outputs"/n for n in ("RSS_deadline_three_experiments.txt","RSS_deadline_three_experiments.tex",
                                            "RSS_title_and_abstract.txt","RSS_extended_abstract_evidence.txt"))
    files.extend((HERE/"runs").glob("*/*.json"))
    files.extend((HERE/"traces").glob("*/*.json.gz"))
    files=sorted(set(files))
    hashes={}
    tmp=archive_path.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w") as out:
        for p in files:
            data=p.read_bytes()
            name=p.relative_to(ROOT).as_posix()
            hashes[name]=hashlib.sha256(data).hexdigest()
            if name in source:
                assert hashes[name]==source[name]
            out.writestr(name,data,compress_type=ZIP_STORED if p.suffix in (".gz",".zip") else ZIP_DEFLATED)
        out.writestr("SHA256.json",json.dumps(hashes),compress_type=ZIP_DEFLATED)
    with ZipFile(tmp) as check:
        assert check.testzip() is None
        assert all(hashlib.sha256(check.read(n)).hexdigest()==h for n,h in hashes.items())
    tmp.replace(archive_path)
    print(len(files),"verified archive entries",archive_path.stat().st_size,"bytes")


if __name__=="__main__":
    main()
