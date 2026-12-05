from __future__ import annotations

from typing import Any

import torch


def configure_torch_runtime(cfg: dict[str, Any]) -> None:
    """Apply performance settings that preserve float32 experiment semantics.

    The hierarchical policy is small and the environment is usually the bottleneck.
    We therefore avoid mixed precision by default. TF32 can be enabled for CUDA
    matrix multiplications because it does not change the privacy mechanism or the
    stochastic experiment design. Deterministic runs override backend benchmarking.
    """

    tcfg = cfg.get("training", {})
    deterministic = bool(tcfg.get("deterministic_torch", False))
    allow_tf32 = bool(tcfg.get("allow_tf32", True))

    try:
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    except Exception:
        pass

    if torch.cuda.is_available():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cudnn.benchmark = not deterministic


def make_adam(parameters, learning_rate: float, eps: float, cfg: dict[str, Any], device: torch.device):
    """Construct Adam, using the fused CUDA kernel when available and requested."""

    fused_requested = bool(cfg.get("training", {}).get("fused_optimizer", True))
    kwargs = {"lr": float(learning_rate), "eps": float(eps)}
    if fused_requested and device.type == "cuda":
        try:
            return torch.optim.Adam(parameters, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.Adam(parameters, **kwargs)
