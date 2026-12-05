import json
from contextlib import nullcontext
from unittest.mock import patch

import torch
from common import HERE, PROTOCOL, digest, setup


def cpu_device(cfg):
    if cfg["training"]["device"] != "cpu":
        raise ValueError("CPU pilot requires an explicit CPU profile")
    return torch.device("cpu")


if __name__ == "__main__":
    args, spec, cfg, run = setup()
    from icra_privacy import trainer
    if (run / "train").exists():
        raise FileExistsError(run / "train")
    # V8's only device selector mandates CUDA. The named CPU pilot adapts that
    # selector explicitly. The model, PPO update and simulator are original V8.
    device_override = patch.object(trainer, "_device_from_cfg", cpu_device) if args.profile == "pilot" else nullcontext()
    with device_override:
        checkpoint = trainer.train(cfg, args.seed, run / "train")
    record = {
        "seed": args.seed, "profile": args.profile, "v8_archive_sha256": digest(args.archive),
        "checkpoint_sha256": digest(checkpoint), "config_sha256": digest(run / "train/config.yaml"),
        "protocol_sha256": digest(HERE / "protocol.json"),
        "train_script_sha256": digest(__file__), "common_sha256": digest(HERE / "common.py")
    }
    (run / "checkpoint_identity.json").write_text(json.dumps(record, indent=2))
    print(args.profile, args.seed, record["checkpoint_sha256"], flush=True)
