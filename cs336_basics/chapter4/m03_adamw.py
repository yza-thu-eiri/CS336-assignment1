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

        super().__init__(params, defaults)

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

                g = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1

                t = state["t"]
                m = state["m"]
                v = state["v"]

                # TODO 1: 修正学习率
                alpha_t = lr * math.sqrt(1-beta2 ** t) / (1 - beta1 ** t)

                # TODO 2: 权重衰减
                p.sub_(lr * weight_decay * p)

                # TODO 3: 一阶矩
                m = beta1 * m + (1 - beta1) * g

                # TODO 4: 二阶矩
                v = beta2 * v + (1 - beta2) * g ** 2

                state["m"] = m
                state["v"] = v

                # TODO 5: 参数更新
                p.sub_(alpha_t * m / (v.sqrt() + eps))

        return loss