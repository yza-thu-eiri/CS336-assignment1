"""Section 5.1: AI-assisted self-study implementation; not a formal submission."""
import numpy as np
import torch


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = np.random.randint(
        0, len(dataset) - context_length, size=batch_size
    )
    indices = starts[:, None] + np.arange(context_length)[None, :]
    x = torch.tensor(dataset[indices], dtype=torch.long, device=device)
    y = torch.tensor(dataset[indices + 1], dtype=torch.long, device=device)
    return x, y
