# 05 — RoPE | Assignment 1, Version 26.0.3, §3.4.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_rope
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 LM 使用绝对位置 embedding；没有发现可直接迁移的独立 RoPE 实现。

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        # [MASK 05-A] 按教材保存必要配置；如使用预计算，建立对应 buffer。
        raise NotImplementedError("05-A")

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # [MASK 05-B] 实现给定位置的 RoPE 旋转及任意 batch 维度合同。
        raise NotImplementedError("05-B")
