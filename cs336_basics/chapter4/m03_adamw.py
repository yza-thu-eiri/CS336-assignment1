"""CS336 Assignment 1, Section 4.3: AdamW (Algorithm 1).

Fill-in exercise: AI supplied the optimizer scaffolding; student completes
the API arguments, state initialization, and core mathematical operations.
Replace every executable ... before running the official test.
"""

import math
from collections.abc import Callable
import torch


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        # TODO 1: register the parameters and default hyperparameters.
        super().__init__(..., ...)

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                # TODO 2: get the current gradient and per-parameter state.
                g = ...
                state = self.state[...]

                if len(state) == 0:
                    # TODO 3: initialize the step counter and both moments.
                    state["t"] = ...
                    state["m"] = ...
                    state["v"] = ...

                # TODO 4: advance the step counter (Algorithm 1 starts at t=1).
                state["t"] = ...
                t = state["t"]
                m = state["m"]
                v = state["v"]

                # TODO 5: compute the bias-corrected learning rate.
                alpha_t = ...

                # TODO 6: decoupled weight decay (in-place on p).
                p.sub_(...)

                # TODO 7: update the first and second moment estimates.
                m = ...
                v = ...
                state["m"] = m
                state["v"] = v

                # TODO 8: apply the moment-adjusted parameter update in-place.
                p.sub_(...)

        return loss
