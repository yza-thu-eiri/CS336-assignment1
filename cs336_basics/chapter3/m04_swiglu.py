# 04 — SwiGLU FFN | Assignment 1, Version 26.0.3, §3.4.2
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k 'test_swiglu or test_silu_matches_pytorch'
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F3 保留构造参数保存及 FFN 调用框架；GELU、bias、dropout 及旧投影全部移出。

import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        # [MASK 04-A] 按 §3.4.2 建立所需的无 bias 投影，并核对 d_ff 要求。
        raise NotImplementedError("04-A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [MASK 04-B] 完成 SwiGLU 前向计算；旧 GELU 路径与目标不一致。
        raise NotImplementedError("04-B")


def silu(x: torch.Tensor) -> torch.Tensor:
    # [MASK 04-C] 完成独立 SiLU，满足 test_silu_matches_pytorch。
    raise NotImplementedError("04-C")
