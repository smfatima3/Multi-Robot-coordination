"""Read training progress from the authenticated account without starting a worker."""
import concurrent.futures
import json
from pathlib import Path

import modal


def main():
    handle = json.loads(Path(__file__).with_name("remote_handle.json").read_text())
    volume = modal.Volume.from_name("rss-v8-coordination-results")
    run = handle["run"]

    def read(name):
        return b"".join(volume.read_file(f"{run}/{name}")).decode()

    try:
        progress = json.loads(read("progress.json"))
    except FileNotFoundError:
        progress = {"state": "starting"}
    print(json.dumps(progress), flush=True)
    stage = "e2" if "E2" in progress["state"] and "withheld" not in progress["state"] else "e1"
    def seed_progress(seed):
        try:
            lines = read(f"{stage}/full/{seed}/train/updates.jsonl").splitlines()
            if lines:
                last = json.loads(lines[-1])
                return [seed,last["update"] + 1,last["updates_total"],last["global_environment_steps"]]
        except FileNotFoundError:
            pass
        return [seed,0]
    if progress["state"].startswith("training"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            print(list(pool.map(seed_progress,range(6201,6209))),flush=True)
    call = modal.FunctionCall.from_id(handle["call_id"])
    try:
        print("TERMINAL",call.get(timeout=0),flush=True)
    except TimeoutError:
        print("RUNNING",flush=True)

if __name__ == "__main__":
    main()
