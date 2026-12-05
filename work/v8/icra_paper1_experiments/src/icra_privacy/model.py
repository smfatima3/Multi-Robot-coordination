from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .contexts import LAYER_NAMES
from .privacy import l2_clip, layer_sigmas_tensor


def _activation(name: str) -> type[nn.Module]:
    key = name.lower()
    if key == "tanh":
        return nn.Tanh
    if key == "relu":
        return nn.ReLU
    if key == "gelu":
        return nn.GELU
    raise ValueError(f"Unknown activation: {name}")


def mlp(input_dim: int, hidden: list[int], output_dim: int, activation: str) -> nn.Sequential:
    act = _activation(activation)
    dims = [input_dim, *hidden, output_dim]
    layers: list[nn.Module] = []
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class HierarchicalActorCritic(nn.Module):
    def __init__(self, context_dims: dict[str, int], n_actions: int, cfg: dict[str, Any]):
        super().__init__()
        mcfg = cfg["model"]
        emb_dim = int(mcfg["embedding_dim"])
        activation = str(mcfg.get("activation", "tanh"))
        enc_hidden = [int(x) for x in mcfg["encoder_hidden"]]
        self.layer_names = tuple(LAYER_NAMES)
        self.embedding_dim = emb_dim
        self.n_actions = int(n_actions)
        self.alignment_threshold = float(mcfg["alignment_threshold"])
        self.group_feature_layer = str(mcfg.get("group_feature_layer", "individual"))
        self.clip_norms = {k: float(v) for k, v in mcfg["message_clip_norms"].items()}

        self.encoders = nn.ModuleDict(
            {
                layer: mlp(int(context_dims[layer]), enc_hidden, emb_dim, activation)
                for layer in self.layer_names
            }
        )
        actor_in = emb_dim * (len(self.layer_names) + 1)
        critic_in = emb_dim * len(self.layer_names)
        self.actor = mlp(actor_in, [int(x) for x in mcfg["actor_hidden"]], self.n_actions, activation)
        self.critic = mlp(critic_in, [int(x) for x in mcfg["critic_hidden"]], 1, activation)

    def encode_clean(self, contexts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        encoded: dict[str, torch.Tensor] = {}
        for layer in self.layer_names:
            x = contexts[layer]
            if x.ndim != 3:
                raise ValueError(f"Expected {layer} contexts [B,N,D], got {tuple(x.shape)}")
            encoded[layer] = self.encoders[layer](x)
        return encoded

    def clipped_messages(self, clean: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            layer: l2_clip(clean[layer], self.clip_norms[layer])
            for layer in self.layer_names
        }

    def privatize_messages(
        self,
        clipped: dict[str, torch.Tensor],
        noise_eps: dict[str, torch.Tensor] | None,
        allocation_fractions: torch.Tensor,
        total_rho_per_release: float,
        privacy_enabled: bool,
        diagnostic_layer: str | None = None,
        diagnostic_std: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if allocation_fractions.ndim != 2:
            raise ValueError("allocation_fractions must have shape [B,3]")
        sigmas = layer_sigmas_tensor(total_rho_per_release, allocation_fractions, self.clip_norms)
        messages: dict[str, torch.Tensor] = {}
        for layer in self.layer_names:
            base = clipped[layer]
            if privacy_enabled:
                if noise_eps is None:
                    eps = torch.randn_like(base)
                else:
                    eps = noise_eps[layer]
                sigma = sigmas[layer].view(-1, 1, 1)
                msg = base + sigma * eps
            else:
                msg = base
            if diagnostic_layer == layer and float(diagnostic_std) > 0.0:
                msg = msg + float(diagnostic_std) * torch.randn_like(msg)
            messages[layer] = msg
        return messages

    def alignment(
        self,
        messages: dict[str, torch.Tensor],
        alignment_weights: torch.Tensor,
        staleness_messages: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pairwise score and boolean group mask with shapes [B,N,N]."""
        source = staleness_messages if staleness_messages is not None else messages
        batch_size, n_agents, _ = next(iter(messages.values())).shape
        if alignment_weights.ndim == 1:
            alignment_weights = alignment_weights.view(1, -1).expand(batch_size, -1)
        if alignment_weights.shape != (batch_size, len(self.layer_names)):
            raise ValueError(
                f"alignment_weights must be [B,3], got {tuple(alignment_weights.shape)}"
            )

        lhs = torch.stack([messages[layer] for layer in self.layer_names], dim=1)
        rhs = torch.stack([source[layer] for layer in self.layer_names], dim=1)
        lhs = F.normalize(lhs, p=2, dim=-1, eps=1e-12)
        rhs = F.normalize(rhs, p=2, dim=-1, eps=1e-12)
        pairwise = torch.matmul(lhs, rhs.transpose(-1, -2))  # [B,L,N,N]
        score = (pairwise * alignment_weights[:, :, None, None]).sum(dim=1)

        eye = torch.eye(n_agents, dtype=torch.bool, device=score.device).unsqueeze(0)
        mask = (score > self.alignment_threshold) & (~eye)
        return score, mask

    @staticmethod
    def group_feature(messages: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(messages.dtype)
        counts = weights.sum(dim=-1, keepdim=True)
        aggregated = torch.matmul(weights, messages)
        safe_counts = torch.clamp(counts, min=1.0)
        aggregated = aggregated / safe_counts
        zeros = torch.zeros_like(aggregated)
        return torch.where(counts > 0.0, aggregated, zeros)

    def forward(
        self,
        contexts: dict[str, torch.Tensor],
        allocation_fractions: torch.Tensor,
        total_rho_per_release: float,
        privacy_enabled: bool,
        alignment_weights: torch.Tensor,
        noise_eps: dict[str, torch.Tensor] | None = None,
        diagnostic_layer: str | None = None,
        diagnostic_std: float = 0.0,
        stale_messages: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        clean = self.encode_clean(contexts)
        clipped = self.clipped_messages(clean)
        messages = self.privatize_messages(
            clipped=clipped,
            noise_eps=noise_eps,
            allocation_fractions=allocation_fractions,
            total_rho_per_release=total_rho_per_release,
            privacy_enabled=privacy_enabled,
            diagnostic_layer=diagnostic_layer,
            diagnostic_std=diagnostic_std,
        )
        score, mask = self.alignment(messages, alignment_weights, stale_messages)
        group_source = stale_messages[self.group_feature_layer] if stale_messages is not None else messages[self.group_feature_layer]
        group = self.group_feature(group_source, mask)
        actor_input = torch.cat([clean[layer] for layer in self.layer_names] + [group], dim=-1)
        logits = self.actor(actor_input)

        pooled = torch.cat([clean[layer].mean(dim=1) for layer in self.layer_names], dim=-1)
        value = self.critic(pooled).squeeze(-1)

        with torch.no_grad():
            clean_score, clean_mask = self.alignment(
                clipped,
                alignment_weights,
                staleness_messages=None,
            )
        return {
            "logits": logits,
            "value": value,
            "messages": messages,
            "clipped_messages": clipped,
            "clipping_frequency": {layer: (torch.linalg.vector_norm(clean[layer], dim=-1) > self.clip_norms[layer]).float().mean() for layer in self.layer_names},
            "alignment_score": score,
            "group_mask": mask,
            "clean_alignment_score": clean_score,
            "clean_group_mask": clean_mask,
        }


def alignment_weights_tensor(cfg: dict[str, Any], batch_size: int, device: torch.device) -> torch.Tensor:
    mapping = cfg["model"]["alignment_weights"]
    row = torch.tensor([float(mapping[name]) for name in LAYER_NAMES], dtype=torch.float32, device=device)
    if not torch.isclose(row.sum(), torch.tensor(1.0, device=device), atol=1e-6):
        raise ValueError(f"Alignment weights must sum to one, got {float(row.sum())}")
    return row.view(1, -1).expand(batch_size, -1)
