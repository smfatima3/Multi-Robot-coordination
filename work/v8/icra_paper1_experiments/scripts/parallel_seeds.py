#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_seed_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def detect_gpu_ids() -> list[str]:
    # Never widen a scheduler/container CUDA visibility mask.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    override = os.environ.get('GPU_IDS', '').strip()
    if visible is not None:
        ids = [x.strip() for x in visible.split(',') if x.strip()]
        if not ids or '-1' in ids:
            raise RuntimeError('No GPUs exposed by CUDA_VISIBLE_DEVICES')
        if override:
            selected = [x.strip() for x in override.split(',') if x.strip()]
            if not set(selected).issubset(ids):
                raise RuntimeError('GPU_IDS must be a subset of CUDA_VISIBLE_DEVICES tokens')
            ids = selected
    elif override:
        ids = [x.strip() for x in override.split(',') if x.strip()]
    else:
        if shutil.which('nvidia-smi') is None:
            raise RuntimeError('NVIDIA GPU discovery unavailable; CPU fallback is prohibited')
        proc = subprocess.run(
            ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
            check=True, capture_output=True, text=True)
        ids = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not ids or len(set(ids)) != len(ids) or '-1' in ids:
        raise RuntimeError('Missing or duplicate GPU identifiers')
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run one subprocess per seed with bounded GPU-aware concurrency.'
    )
    parser.add_argument('--seeds', required=True, help='Comma-separated integer seeds')
    parser.add_argument(
        '--jobs-per-gpu',
        type=int,
        default=int(os.environ.get('JOBS_PER_GPU', '2')),
        help='Concurrent subprocesses per visible GPU. Default: JOBS_PER_GPU or 2.',
    )
    parser.add_argument('--log-dir', default='logs/parallel')
    parser.add_argument('command', nargs=argparse.REMAINDER, help='Command after --; use {seed} and {seed3} placeholders')
    args = parser.parse_args()

    command = list(args.command)
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        raise SystemExit('No command supplied. Example: parallel_seeds.py --seeds 0,2 -- python ... --seed {seed}')
    if args.jobs_per_gpu < 1:
        raise SystemExit('--jobs-per-gpu must be >= 1')

    seeds = parse_seed_list(args.seeds)
    if not seeds:
        raise SystemExit('Seed list is empty')
    gpu_ids = detect_gpu_ids()
    slots = [gpu for gpu in gpu_ids for _ in range(args.jobs_per_gpu)]
    available = queue.Queue()
    for gpu in slots:
        available.put(gpu)

    root = Path(__file__).resolve().parents[1]
    log_dir = root / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures: list[tuple[int, int]] = []

    def run_one(index: int, seed: int) -> tuple[int, int]:
        gpu = available.get()
        try:
            cmd = [token.replace('{seed3}', f'{seed:03d}').replace('{seed}', str(seed)) for token in command]
            env = os.environ.copy()
            if gpu != '':
                env['CUDA_VISIBLE_DEVICES'] = gpu
            env.setdefault('OMP_NUM_THREADS', '1')
            env.setdefault('MKL_NUM_THREADS', '1')
            env.setdefault('NUMEXPR_NUM_THREADS', '1')
            log_path = log_dir / f'seed_{seed:03d}.log'
            with log_path.open('w', encoding='utf-8') as handle:
                handle.write('COMMAND: ' + ' '.join(cmd) + '\n')
                handle.write(f'CUDA_VISIBLE_DEVICES={env.get("CUDA_VISIBLE_DEVICES", "<unset>")}\n')
                handle.flush()
                proc = subprocess.run(cmd, cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT)
            with lock:
                print(f"seed={seed} exit={proc.returncode} log={log_path}", flush=True)
            return seed, int(proc.returncode)
        finally:
            available.put(gpu)

    max_workers = min(len(seeds), len(slots))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_one, idx, seed) for idx, seed in enumerate(seeds)]
        for fut in as_completed(futures):
            seed, code = fut.result()
            if code != 0:
                failures.append((seed, code))

    if failures:
        print('Failed seed jobs:', failures, file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
