"""Compare a chosen start with the compact article data, including controller actions."""
import argparse
import gzip
import json

from analyze import DATA, KEY, LOCK
from study import START, block, digest, manifest


def replay(study, index):
    archive = DATA / f"e{study}.jsonl.gz"
    report = json.loads((DATA / f"e{study}.json").read_bytes())
    assert digest(archive.read_bytes()) == report["data_sha256"]
    with gzip.open(archive, "rt", encoding="utf8") as f:
        reference = next(json.loads(line) for i, line in enumerate(f) if i == index)
    regenerated = block((study, index, KEY))
    assert regenerated == reference, (study, index, "replay differs")
    print(f"E{study}: seed {reference['seed']}, {len(reference['arms'])} exact policy matches.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=int, choices=list(START))
    parser.add_argument("index", type=int, nargs="+")
    args = parser.parse_args()
    assert __debug__ and LOCK == manifest(), "Source or runtime differs from lock"
    for i in args.index:
        if not 0 <= i < (128 if args.study == 4 else 64):
            parser.error("Index outside the study's held-out sample.")
        replay(args.study, i)
