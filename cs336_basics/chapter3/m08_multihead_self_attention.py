# 08 — Causal Multi-Head Self-Attention | Assignment 1, Version 26.0.3, §3.4.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f2_attention_candidate.py
# 验收: uv run pytest -k test_multihead_self_attention
# 学生复习 MHA 计算主线，AI 补充接口与张量操作；不计为独立编码作业。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 复用旧 F2 的投影、拆分 head、合并及输出投影思路；普通 MHA 使用相同 head 数。

"""
Problem (multihead_self_attention) — 5 分 | §3.4.5, pp.25–26

题目背景
MHA 对多个 head 分别执行 SDPA，然后拼接并做输出投影：
    MultiHead(Q,K,V) = Concat(head_1, ..., head_h)
    head_i = Attention(Q_i,K_i,V_i)
    MHA(x) = W_O MultiHead(W_Q x, W_K x, W_V x)
h = num_heads；d_k = d_v = d_model / h。
W_Q、W_K、W_V 形状 (h*d_k, d_model)，W_O 形状 (d_model,h*d_v)，
本题中都等于 (d_model,d_model)。
训练时必须阻止位置 i 访问未来位置 j > i。

交付要求
实现 torch.nn.Module 的因果多头自注意力。
本骨架接口：
    CausalMultiHeadSelfAttention(d_model, num_heads, max_seq_len=None,
                                 theta=None)
    forward(x_attn, token_positions=None) -> Tensor
输入典型形状 (B,T,d_model)，输出同形状。
使用 m01 Linear 完成无 bias Q/K/V/O 投影。
Q/K/V 应按全部 head 批量计算，总共三个投影矩阵乘法；
合并 QKV 为一次矩阵乘法是教材 stretch goal，不要求。
用 m07 执行带 causal mask 的 SDPA；True 表示可关注。
普通 MHA 测试不应用 RoPE；RoPE 版本用 m05 旋转 Q、K，
不旋转 V，且每个 head 使用同样的旋转定义。
RoPE 维度为 d_model//num_heads；token_positions 为可选位置输入。
不要使用内置 MultiheadAttention 或内置 SDPA。

复习任务
08-A：理解四组自定义 Linear、相同 head 数及可选 RoPE。
08-B：理解拆分 head、转置、位置广播、因果掩码及输出恢复。

验收
tests/adapters.py::run_multihead_self_attention(
    d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight,
    o_proj_weight, in_features)
tests/adapters.py::run_multihead_self_attention_with_rope(
    d_model, num_heads, max_seq_len, theta, q_proj_weight, k_proj_weight,
    v_proj_weight, o_proj_weight, in_features, token_positions=None)
命令：uv run pytest -k test_multihead_self_attention
该筛选涵盖无 RoPE 与有 RoPE 两个测试。

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
本文件为复习参考；官方 adapter 尚未完成。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn

from .m01_linear import Linear
from .m05_rope import RotaryPositionalEmbedding
from .m07_scaled_dot_product_attention import scaled_dot_product_attention


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len=None, theta=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # 普通 MHA：Q、K、V、O 的权重均为 [d_model, d_model]。
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.o_proj = Linear(d_model, d_model)

        self.rope = (
            RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len)
            if theta is not None else None
        )

    def forward(self, x_attn: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        sequence_length = x_attn.shape[-2]

        # [..., T, d_model] -> [..., T, H, d_head] -> [..., H, T, d_head]
        head_shape = (*x_attn.shape[:-1], self.num_heads, self.head_dim)
        q = self.q_proj(x_attn).reshape(head_shape).transpose(-3, -2)
        k = self.k_proj(x_attn).reshape(head_shape).transpose(-3, -2)
        v = self.v_proj(x_attn).reshape(head_shape).transpose(-3, -2)

        # 只旋转 Q/K；插入长度为 1 的 head 轴，供所有 head 广播。
        positions = torch.arange(sequence_length, device=x_attn.device)
        if self.rope is not None:
            if token_positions is None:
                token_positions = positions
            token_positions = token_positions.unsqueeze(-2)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        # [T, T]，每个 query 只允许访问当前及此前的 key。
        mask = positions[:, None] >= positions[None, :]

        attention_result = scaled_dot_product_attention(q, k, v, mask)

        # [..., H, T, d_head] -> [..., T, H, d_head] -> [..., T, d_model]
        output = attention_result.transpose(-3, -2).flatten(-2)
        return self.o_proj(output)
