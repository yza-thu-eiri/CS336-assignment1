# 02 — Embedding | Assignment 1, Version 26.0.3, §3.3.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_embedding
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史代码使用内置 Embedding，无可直接迁移的自定义查表实现。

import torch
from torch import nn


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        # [MASK 02-A] 按教材创建、注册并初始化 embedding 矩阵。
        raise NotImplementedError("02-A")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # [MASK 02-B] 按 token_ids 查表并返回官方要求形状。
        raise NotImplementedError("02-B")
