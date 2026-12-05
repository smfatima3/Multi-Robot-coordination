import copy

import torch
import yaml

from icra_privacy.model import HierarchicalActorCritic, alignment_weights_tensor


def cfg():
    with open("configs/base.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_model_shapes_and_no_self_edges():
    c = cfg()
    model = HierarchicalActorCritic({"global": 8, "zone": 12, "individual": 8}, 5, c)
    b, n = 3, 4
    contexts = {
        "global": torch.randn(b, n, 8),
        "zone": torch.randn(b, n, 12),
        "individual": torch.randn(b, n, 8),
    }
    alloc = torch.full((b, 3), 1.0 / 3.0)
    out = model(
        contexts,
        allocation_fractions=alloc,
        total_rho_per_release=0.05,
        privacy_enabled=True,
        alignment_weights=alignment_weights_tensor(c, b, torch.device("cpu")),
    )
    assert out["logits"].shape == (b, n, 5)
    assert out["value"].shape == (b,)
    mask = out["group_mask"]
    assert mask.shape == (b, n, n)
    assert not torch.diagonal(mask, dim1=1, dim2=2).any()


def test_messages_are_clipped_before_noise():
    c = cfg()
    model = HierarchicalActorCritic({"global": 8, "zone": 12, "individual": 8}, 5, c)
    contexts = {"global": torch.randn(2, 3, 8) * 100, "zone": torch.randn(2, 3, 12) * 100, "individual": torch.randn(2, 3, 8) * 100}
    alloc = torch.full((2, 3), 1 / 3)
    out = model(contexts, alloc, 0.05, False, alignment_weights_tensor(c, 2, torch.device("cpu")))
    for layer, tensor in out["clipped_messages"].items():
        assert torch.all(torch.linalg.vector_norm(tensor, dim=-1) <= 1.000001)
