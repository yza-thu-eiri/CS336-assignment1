# 08 — Causal Multi-Head Self-Attention | Assignment 1, Version 26.0.3, §3.4.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f2_attention_candidate.py
# 验收: uv run pytest -k test_multihead_self_attention
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F2 的 Q/K/V 投影及 view、输出合并/投影逻辑保留。属性 n_q_heads/n_kv_heads/head_dim 与 q_proj/k_proj/v_proj/o_proj 是历史命名。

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
