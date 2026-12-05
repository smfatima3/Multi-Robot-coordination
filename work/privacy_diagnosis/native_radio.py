"""Original frozen V8 private sender and receiver, with a deterministic dispatch readout.

At an accepted link, the native pathway averages admitted *released individual*
embeddings. The readout maps the resulting vector to the closest clean self-state
template for that map. An unloaded robot at a rack becomes one tentative rack
report. Self-state carries no request flag; this is a transparent coordinate
proxy, not a learned shelf detector. With an empty neighborhood the native peer
aggregate is zero and there is no dispatch report. The readout receives only
the native admission indication, aggregate and static public map.
"""
import hashlib
import io
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "work/v8/icra_paper1_experiments/src"
sys.path.insert(0, str(SRC))
from icra_privacy.contexts import LAYER_NAMES, extract_contexts
from icra_privacy.model import HierarchicalActorCritic, alignment_weights_tensor
from icra_privacy.privacy import l2_clip, per_release_rho_from_window_epsilon

WEIGHTS = ROOT / "outputs/RSS_Modal_full_evidence.zip"
SOURCE_ZIP = ROOT / "work/modal_job/inputs/ICRA_experimentation_v8.zip"
WEIGHTS_SHA = "8bb5ce24750fbbaf1bf5f789399e0c9af585d9062650ef178843821aa47d4c2b"
SOURCE_SHA = "0fa92363f9d5e1713e6f8fcd420956bfd647392fd969fbcdfcedc1e4ad3cbcbc"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def validate_sources():
    if digest(WEIGHTS.read_bytes()) != WEIGHTS_SHA or digest(SOURCE_ZIP.read_bytes()) != SOURCE_SHA:
        raise ValueError("V8 input digest mismatch")
    with ZipFile(SOURCE_ZIP) as archive:
        for name in ("contexts.py", "model.py", "privacy.py"):
            local = SRC / "icra_privacy" / name
            if local.read_bytes() != archive.read("icra_paper1_experiments/src/icra_privacy/" + name):
                raise ValueError("Unverified V8 source " + name)


@lru_cache(maxsize=8)
def load_frozen(seed):
    if seed not in range(6201, 6209):
        raise ValueError("Expected a full-budget seed from 6201 to 6208")
    validate_sources()
    prefix = f"e1/full/{seed}/"
    with ZipFile(WEIGHTS) as archive:
        receipt = json.loads(archive.read(prefix + "checkpoint_identity.json"))
        weights = archive.read(prefix + "train/checkpoint.pt")
        config = archive.read(prefix + "train/config.yaml")
        if digest(weights) != receipt["checkpoint_sha256"] or digest(config) != receipt["config_sha256"]:
            raise ValueError("Checkpoint or config identity mismatch")
    cfg = yaml.safe_load(config)
    state = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    meta = state["extra"]
    assert meta["seed"] == seed and meta["n_agents"] == 4 and meta["global_environment_steps"] == 2002944
    model = HierarchicalActorCritic(meta["context_dims"], meta["n_actions"], cfg).eval()
    model.load_state_dict(state["model_state"], strict=True)
    assert model.group_feature_layer == "individual" and model.alignment_threshold == 0.9
    assert model.embedding_dim == 32 and all(model.clip_norms[k] == 1 for k in LAYER_NAMES)
    assert all(math.isclose(cfg["privacy"]["allocation_fractions"][k], 1/3) for k in LAYER_NAMES)
    weights_tensor = alignment_weights_tensor(cfg, 1, torch.device("cpu"))
    torch.testing.assert_close(weights_tensor, torch.full((1,3), 1/3))
    return model, weights_tensor, receipt["checkpoint_sha256"]


class NativeRadio:
    def __init__(self, checkpoint_seed, mechanism_seed):
        self.model, self.weights, self.checkpoint_sha256 = load_frozen(checkpoint_seed)
        self.rho = per_release_rho_from_window_epsilon(20.0, 1e-5, 500)
        generator = torch.Generator().manual_seed(int(mechanism_seed))
        self.noise = torch.randn((500, 3, 4, 32), generator=generator)
        self.t = 0
        self.templates = None
        self.template_targets = []

    def _build_templates(self, grid_shape, racks):
        height, width = grid_shape
        racks = set(racks)
        rows = []
        for y in range(height):
            for x in range(width):
                for load in (0, 1):
                    for direction in range(4):
                        row = [x/(width-1), y/(height-1), load, 0, 0, 0, 0, int((x,y) not in racks)]
                        row[3+direction] = 1
                        rows.append(row)
                        self.template_targets.append((x,y) if (x,y) in racks and load == 0 else None)
        encoded = self.model.encoders["individual"](torch.tensor(rows, dtype=torch.float32))
        self.templates = l2_clip(encoded, self.model.clip_norms["individual"])

    @torch.inference_mode()
    def step(self, obs, progress, grid_shape, rack_positions):
        if self.t >= 500:
            raise ValueError("NativeRadio enforces 500 releases per sender per episode")
        if len(obs) != 4 or not math.isclose(float(progress), self.t/500, abs_tol=1e-6):
            raise ValueError("Expected four native observations and the current public step fraction t/500")
        contexts = extract_contexts(obs, progress, grid_shape)
        inputs = {k: torch.from_numpy(contexts[k]).unsqueeze(0) for k in LAYER_NAMES}
        noise = {layer:self.noise[self.t, index].unsqueeze(0) for index,layer in enumerate(LAYER_NAMES)}
        clipped = self.model.clipped_messages(self.model.encode_clean(inputs))
        messages = self.model.privatize_messages(clipped, noise, self.weights, self.rho, True)
        _, mask = self.model.alignment(messages, self.weights)
        assert torch.equal(mask, mask.transpose(1,2)) and not mask.diagonal(dim1=1, dim2=2).any()
        self.t += 1
        edges = int(mask.sum().item()) // 2
        reports = [set() for _ in range(4)]
        if edges:
            if self.templates is None:
                self._build_templates(grid_shape, rack_positions)
            grouped = self.model.group_feature(messages["individual"], mask)[0]
            for receiver in torch.where(mask[0].any(dim=1))[0].tolist():
                distance = (self.templates - grouped[receiver]).square().sum(-1)
                target = self.template_targets[int(distance.argmin())]
                if target is not None:
                    reports[receiver].add(target)
        return reports, edges
