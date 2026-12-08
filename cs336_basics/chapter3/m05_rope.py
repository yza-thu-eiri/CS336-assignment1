# 05 — RoPE | Assignment 1, Version 26.0.3, §3.4.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_rope
# 本轮由学生解释计算设计，AI 据此提供复习实现；不计为独立编码作业。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 LM 使用绝对位置 embedding；没有发现可直接迁移的独立 RoPE 实现。

"""
Problem (rope) — 2 分 | §3.4.3, pp.22–23

题目背景
本次使用 Rotary Position Embeddings（RoPE）代替旧模型的
绝对位置 embedding。对位置 i 的向量 x，按相邻元素对进行二维旋转。
对第 k 对（k 从 1 开始），角度 θ_(i,k) = i / Θ^((2k-2)/d_k)。
每个二维旋转矩阵为：
    [[cos(θ), -sin(θ)], [sin(θ), cos(θ)]]
完整旋转是这些二维旋转块组成的块对角变换。
RoPE 没有可学习参数；相同旋转可跨 batch、head 和层共享。

交付要求
实现 RotaryPositionalEmbedding：
    __init__(theta: float, d_k: int, max_seq_len: int, device=None)
    forward(x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor
theta 是 Θ；d_k 为 query/key 向量维度；max_seq_len 为最大输入序列长度。
x 形状 (..., seq_len, d_k)；token_positions 形状 (..., seq_len)；
返回与 x 同形状，支持任意数量的前导批次维度。
按 token_positions 选择对应旋转角，而不是默认所有序列从位置 0 开始。
不需要构造完整 d_k × d_k 矩阵。
教材允许预计算二维 sin/cos，并用 register_buffer(persistent=False)
保存非可学习缓存；这是可选优化，不是必须添加的功能。
在 MHA 中仅旋转 Q/K，不旋转 V（集成在 m08）。

复习任务
05-A：理解位置序列与频率序列广播形成角度矩阵，以及 sin/cos 缓存。
05-B：理解位置索引、相邻元素对旋转及交错合并。
尚未在历史仓库中找到独立 RoPE 实现。

验收
tests/adapters.py::run_rope(d_k, theta, max_seq_len,
                            in_query_or_key, token_positions)
命令：uv run pytest -k test_rope

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
本文件为复习参考；官方 adapter 尚未完成。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        # i: [max_seq_len], k: [d_k // 2]（从 0 开始编号）。
        i = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        k = torch.arange(d_k // 2, device=device, dtype=torch.float32)

        # 教材的 2k-2 对应从 1 开始的 k；这里从 0 开始，使用 2k。
        omega = theta ** (-2 * k / d_k)
        angles = i[:, None] * omega[None, :]  # [max_seq_len, d_k // 2]

        # 非可学习缓存：随模块移动设备，但不写入 state_dict。
        self.register_buffer("cos_cache", angles.cos(), persistent=False)
        self.register_buffer("sin_cache", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 依据 token 的实际位置查表：[..., T, d_k // 2]。
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        # 相邻元素两两配对，不构造块对角矩阵。
        a = x[..., 0::2]
        b = x[..., 1::2]
        a_new = a * cos - b * sin
        b_new = a * sin + b * cos

        # [..., T, d_k // 2, 2] -> [..., T, d_k]
        # 按 a0', b0', a1', b1', ... 的顺序恢复特征维度。
        return torch.stack((a_new, b_new), dim=-1).flatten(-2).to(x.dtype)
