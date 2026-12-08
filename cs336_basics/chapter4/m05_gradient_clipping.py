"""CS336 Assignment 1, Section 4.5. AI implementation at student's request."""
from collections.abc import Iterable

import torch


@torch.no_grad()
def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
) -> None:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    total_norm = torch.stack([g.norm(p=2) for g in grads]).norm(p=2)
    scale = (max_l2_norm / (total_norm + 1e-6)).clamp(max=1.0)

    for g in grads:
        g.mul_(scale)
