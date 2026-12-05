from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icra_privacy.io import write_csv, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate evaluation.json files without hard-coded paper values.")
    parser.add_argument("--root", default="results")
    parser.add_argument("--output", default="results/all_evaluations.csv")
    args = parser.parse_args()
    root = ROOT / args.root if not Path(args.root).is_absolute() else Path(args.root)
    rows = []
    for path in sorted(root.rglob("evaluation.json")):
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        summary = payload.get("summary", payload)
        rows.append({"path": str(path.relative_to(ROOT)), **summary})
    if not rows:
        raise SystemExit(f"No evaluation.json files found under {root}")
    out = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    write_csv(out, rows)
    print(out)


if __name__ == "__main__":
    main()
