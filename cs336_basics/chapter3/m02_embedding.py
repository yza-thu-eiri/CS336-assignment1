# 02 — Embedding | Assignment 1, Version 26.0.3, §3.3.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_embedding
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史代码使用内置 Embedding，无可直接迁移的自定义查表实现。

"""
Problem (embedding) — 1 分 | §3.3.1、§3.3.3, pp.17–19

题目背景
Embedding 将整数 token ID 映射到 d_model 维的向量。
模型的第一层使用词表中的每个 token 对应的可学习向量。

交付要求
实现继承 torch.nn.Module 的 Embedding 类：
    __init__(num_embeddings, embedding_dim, device=None, dtype=None)
    forward(token_ids: torch.Tensor) -> torch.Tensor
num_embeddings 为词表大小；embedding_dim 即 d_model。
参数矩阵形状 (num_embeddings, embedding_dim)，最后一维为 d_model。
输入为整数 ID 张量，典型形状 (batch_size, sequence_length)；
输出形状 (batch_size, sequence_length, embedding_dim)。
官方 adapter 也使用一般形状 (...) 的整数输入。
调用父类构造函数，以 nn.Parameter 保存可学习矩阵。
初始化：均值 0、方差 1 的正态分布，截断在 [-3, 3]，
使用 torch.nn.init.trunc_normal_。
禁止 nn.Embedding 和 nn.functional.embedding。

MASK 任务
02-A：构建、注册、初始化 embedding 参数，遵循 device/dtype。
02-B：完成整数 token ID 的向量查表，保持 token 的维度和顺序。
旧模型仅调用内置 Embedding，尚无可直接迁移的独立实现。

验收
tests/adapters.py::run_embedding(vocab_size, d_model, weights, token_ids)
使用指定权重返回对应 embedding，输出与官方快照一致。
命令：uv run pytest -k test_embedding

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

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
