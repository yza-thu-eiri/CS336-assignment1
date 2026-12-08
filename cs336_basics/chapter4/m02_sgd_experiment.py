"""CS336 Assignment 1, Section 4.2: learning_rate_tuning.

SGD implementation follows the handout. The experiment resets the weights
to the same seeded initial tensor for each learning rate.
"""
from collections.abc import Callable
from typing import Optional
import math
import torch


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss


def main():
    torch.manual_seed(42)
    initial_weights = 5 * torch.randn((10, 10))
    learning_rates = (1.0, 1e1, 1e2, 1e3)
    histories = {}

    for lr in learning_rates:
        weights = torch.nn.Parameter(initial_weights.clone())
        opt = SGD([weights], lr=lr)
        history = []
        for t in range(10):
            opt.zero_grad()
            loss = (weights**2).mean()
            history.append(loss.item())
            loss.backward()
            opt.step()
        histories[lr] = history

    print(f"{'step':>4}" + "".join(f"{'lr=' + format(lr, 'g'):>17}" for lr in learning_rates))
    for t in range(10):
        print(f"{t:4d}" + "".join(f"{histories[lr][t]:17.6e}" for lr in learning_rates))


if __name__ == "__main__":
    main()
