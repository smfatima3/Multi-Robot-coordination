from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description='Merge per-seed CSV shards with schema checking.')
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--pattern', default='*.csv')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    paths = sorted(input_dir.glob(args.pattern))
    if not paths:
        raise SystemExit(f'No CSV shards matched {input_dir / args.pattern}')
    frames = [pd.read_csv(path) for path in paths]
    columns = list(frames[0].columns)
    for path, frame in zip(paths[1:], frames[1:]):
        if list(frame.columns) != columns:
            raise RuntimeError(f'CSV schema mismatch in {path}')
    merged = pd.concat(frames, ignore_index=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(out)


if __name__ == '__main__':
    main()
