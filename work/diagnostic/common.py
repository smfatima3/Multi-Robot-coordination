import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Extracted icra_paper1_experiments")
    parser.add_argument("--archive", type=Path, required=True, help="Original V8 ZIP")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["pilot", "full"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    spec = PROTOCOL[args.profile]
    if args.seed not in spec["training_seeds"] or digest(args.archive) != PROTOCOL["v8_archive_sha256"]:
        raise ValueError("Seed or package does not match protocol")
    with zipfile.ZipFile(args.archive) as archive:
        for item in archive.namelist():
            rel = Path(item).relative_to("icra_paper1_experiments")
            if rel.parts and rel.parts[0] in ("src", "configs") and not item.endswith("/"):
                if (args.root / rel).read_bytes() != archive.read(item):
                    raise ValueError(f"Source differs from V8 archive: {rel}")
    sys.path.insert(0, str(args.root.resolve() / "src"))
    from icra_privacy.config import load_config
    cfg = load_config([args.root / "configs" / name for name in ("base.yaml", "method_clean.yaml")])
    if args.profile == "pilot":
        cfg["training"].update(device="cpu", deterministic_torch=True, allow_tf32=False,
                               fused_optimizer=False, cpu_threads=1, total_environment_steps=spec["steps"])
        cfg["environment"]["num_envs"] = spec["num_envs"]
    assert cfg["training"]["device"] == spec["device"]
    assert cfg["training"]["total_environment_steps"] == spec["steps"]
    assert cfg["environment"]["num_envs"] == spec["num_envs"]
    torch.set_num_threads(1)
    return args, spec, cfg, args.out / args.profile / str(args.seed)
