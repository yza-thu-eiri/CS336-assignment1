"""CS336 Assignment 1, Section 4.1: Cross-entropy loss.

Review exercise: student designed the algorithm; AI provided the fill-in scaffold.
Replace each ... with the appropriate argument before running the official test.
"""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute mean cross-entropy from logits (..., vocab_size) and targets (...)."""
    # 1. Maximum logit for each example; preserve broadcastability.
    max_logits = logits.amax(dim=..., keepdim=...)
    shifted_logits = logits - max_logits

    # 2. Sum exponentials over the vocabulary.
    exp_sum = shifted_logits.exp().sum(dim=...)

    # 3. Select the shifted logit for each target token.
    target_logits = torch.gather(
        shifted_logits,
        dim=...,
        index=targets.unsqueeze(...),
    ).squeeze(...)

    # 4. Compute the loss at each position, then average.
    loss = exp_sum.log() - target_logits
    return loss.mean()
