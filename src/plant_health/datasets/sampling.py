"""Host/status sampling owned by Member D."""

from collections import Counter, defaultdict
from torch.utils.data import WeightedRandomSampler
import torch


def host_status_weights(rows):
    counts = Counter(((r["host"], r["health"]) for r in rows))
    states = defaultdict(set)
    for host, health in counts:
        states[host].add(health)
    return torch.tensor(
        [1.0 / (len(states[r["host"]]) * counts[r["host"], r["health"]]) for r in rows],
        dtype=torch.double,
    )


def make_sampler(rows, generator):
    return WeightedRandomSampler(
        host_status_weights(rows), len(rows), replacement=True, generator=generator
    )
