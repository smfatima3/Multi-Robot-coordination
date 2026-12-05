from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EdgeCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, predicted: torch.Tensor, target: torch.Tensor) -> None:
        p = predicted.detach().bool().cpu().numpy().reshape(-1)
        t = target.detach().bool().cpu().numpy().reshape(-1)
        self.tp += int(np.logical_and(p, t).sum())
        self.fp += int(np.logical_and(p, np.logical_not(t)).sum())
        self.fn += int(np.logical_and(np.logical_not(p), t).sum())
        self.tn += int(np.logical_and(np.logical_not(p), np.logical_not(t)).sum())

    def as_metrics(self) -> dict[str, float]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        jaccard = self.tp / max(self.tp + self.fp + self.fn, 1)
        return {
            "edge_precision": float(precision),
            "edge_recall": float(recall),
            "edge_f1": float(f1),
            "edge_jaccard": float(jaccard),
            "edge_tp": float(self.tp),
            "edge_fp": float(self.fp),
            "edge_fn": float(self.fn),
            "edge_tn": float(self.tn),
        }


def group_size(mask: torch.Tensor) -> float:
    return float(mask.to(torch.float32).sum(dim=-1).mean().item())
