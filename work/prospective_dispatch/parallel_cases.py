"""Fill later cases in a running local notebook from its exact locked experiment."""
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DIRECTORY=Path(__file__).resolve().parent/"locked_cpu_run"
SPEC=importlib.util.spec_from_file_location("locked_dispatch_study",DIRECTORY/"experiment.py")
STUDY=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STUDY)


def fill(seed):
    root=DIRECTORY/"runs/heldout"
    lock=json.loads((root/"lock.json").read_bytes())
    assert lock["source"]==STUDY.freeze_hash() and seed in lock["seeds"]
    target=root/"cases"/f"{seed}.json"
    if target.is_file():
        return
    result=STUDY.evaluate(seed)
    data=json.dumps(result,separators=(",",":")).encode()
    if target.exists():
        assert data==target.read_bytes()
        return
    temp=target.with_suffix(f".{os.getpid()}.worker")
    temp.write_bytes(data)
    temp.replace(target)


if __name__=="__main__":
    assert __debug__
    manifest=json.loads((DIRECTORY/"runs/heldout/lock.json").read_bytes())
    # The primary notebook process works upwards. Helpers work downwards.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(fill,reversed(manifest["seeds"])):
            pass
    print("All manifest case files available.",flush=True)
