"""Stable raw-to-coarse aggregation and the taxonomy-defined hierarchical loss."""

from torch import nn
from torch.nn import functional as F
import torch


def coarse_logits(logits, healthy, diseased):
    healthy_logit = torch.logsumexp(logits[:, healthy], dim=1, keepdim=True)
    return torch.cat([healthy_logit, logits[:, diseased]], dim=1)


def health_logit(logits, healthy, diseased):
    return torch.logsumexp(logits[:, diseased], dim=1) - torch.logsumexp(logits[:, healthy], dim=1)


class DiseaseLoss(nn.Module):

    def __init__(self, taxonomy, kind="hierarchical", disease_weight=1.0):
        super().__init__()
        self.kind = kind
        self.weight = disease_weight
        self.healthy = taxonomy.healthy
        self.diseased = taxonomy.diseased
        mapping = torch.zeros(len(taxonomy.classes), dtype=torch.long)
        for j, k in enumerate(self.diseased):
            mapping[k] = j + 1
        self.register_buffer("mapping", mapping)

    def forward(self, logits, targets, normalizers=None):
        coarse = self.mapping[targets]
        positive = coarse > 0
        health = F.binary_cross_entropy_with_logits(
            health_logit(logits, self.healthy, self.diseased), positive.float()
        )
        disease = (
            F.cross_entropy(logits[positive][:, self.diseased], coarse[positive] - 1)
            if positive.any()
            else logits.sum() * 0.0
        )
        n, n_positive = (len(targets), int(positive.sum()))
        total_n, total_positive = normalizers or (n, n_positive)
        scaled_health = health * (n / total_n)
        scaled_disease = disease * (n_positive / total_positive) if total_positive else disease * 0
        if self.kind == "ce":
            total = F.cross_entropy(coarse_logits(logits, self.healthy, self.diseased), coarse)
            total = total * (n / total_n)
        elif self.kind == "hierarchical":
            weight = (
                total_positive / total_n if self.weight == "ce_equivalent" else float(self.weight)
            )
            total = scaled_health + weight * scaled_disease
        else:
            raise ValueError(f"Unknown disease loss: {self.kind}")
        return (
            total,
            {
                "health_loss": health.detach().item(),
                "disease_loss": disease.detach().item(),
                "positive_fraction": positive.float().mean().item(),
            },
        )
