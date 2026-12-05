"""Wait for the submitted call and download its artifacts when the call terminates."""
import json
import os
import time
import zipfile
from pathlib import Path

import modal


def main():
    folder = Path(__file__).resolve().parent
    handle = json.loads((folder / "remote_handle.json").read_text())
    call = modal.FunctionCall.from_id(handle["call_id"])
    volume = modal.Volume.from_name("rss-v8-coordination-results")
    run = handle["run"]
    while True:
        try:
            result = call.get(timeout=55)
            print("Remote call finished", result, flush=True)
            break
        except TimeoutError:
            continue
        except modal.exception.ConnectionError as error:
            print("Connection interrupted", str(error), flush=True)
            time.sleep(15)
    destination = folder / (run + ".zip")
    temp = destination.with_suffix(".part")
    with temp.open("wb") as file:
        for chunk in volume.read_file(f"{run}/evidence.zip"):
            file.write(chunk)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Downloaded evidence failed its CRC check")
        if json.loads(archive.read("progress.json")) != result:
            raise ValueError("Remote call and downloaded evidence have different final states")
    os.replace(temp, destination)
    print("Downloaded", destination, destination.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
