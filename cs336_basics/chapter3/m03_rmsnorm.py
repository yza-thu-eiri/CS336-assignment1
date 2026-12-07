# 03 — RMSNorm | Assignment 1, Version 26.0.3, §3.4.1
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_rmsnorm
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史代码为 LayerNorm，不是 RMSNorm；独立实现留空。

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        # [MASK 03-A] 建立 RMSNorm 的可学习参数及 epsilon。
        raise NotImplementedError("03-A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [MASK 03-B] 完成教材要求的 RMSNorm 与 dtype 处理。
        raise NotImplementedError("03-B")
