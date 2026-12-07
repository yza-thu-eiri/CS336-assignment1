# 08 — Causal Multi-Head Self-Attention | Assignment 1, Version 26.0.3, §3.4.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f2_attention_candidate.py
# 验收: uv run pytest -k test_multihead_self_attention
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F2 的 Q/K/V 投影及 view、输出合并/投影逻辑保留。属性 n_q_heads/n_kv_heads/head_dim 与 q_proj/k_proj/v_proj/o_proj 是历史命名。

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

MASK 任务
08-A：把历史 GQA 构造调整为 MHA，建立属性、四组投影及可选 RoPE。
08-B：处理 m07/m05 所需布局、因果 mask 及旋转，获得
attention_result，形状 (B,T,H,D)，以供保留的旧合并逻辑使用。
已保留历史 F2 的投影、view、输出合并及输出投影逻辑。
历史 n_q_heads、n_kv_heads 等属性名仍被保留代码引用；
完成构造时须检查一致性。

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
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len=None, theta=None):
        super().__init__()
        self.d_model = d_model
        # [MASK 08-A] 将旧 GQA 构造改为 MHA：设置 head 属性，用 m01 建立 Q/K/V/O 投影，处理可选 RoPE。
        raise NotImplementedError("08-A")

    def forward(self, x_attn: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, sequence_length, _ = x_attn.shape

        q = self.q_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_q_heads,
            self.head_dim,
        )

        k = self.k_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )

        v = self.v_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )

        # [MASK 08-B] 适配 m05/m07 的输入布局、因果 mask 和可选 RoPE；得到 [B,T,Hq,D] 的 attention_result。
        raise NotImplementedError("08-B")

        output = attention_result.reshape(
            batch_size,
            sequence_length,
            self.n_q_heads * self.head_dim,
        )

        attn_out = self.o_proj(output)
        return attn_out
