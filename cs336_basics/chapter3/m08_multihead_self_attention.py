# 08 — Causal Multi-Head Self-Attention | Assignment 1, Version 26.0.3, §3.4.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f2_attention_candidate.py
# 验收: uv run pytest -k test_multihead_self_attention
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 保留既有投影、head 布局和输出投影；检查 GQA 与 MHA 接口、RoPE 和外部模块依赖。
# TODO: 完成 run_multihead_self_attention 和 run_multihead_self_attention_with_rope。

import torch
from torch import nn
# TODO: 历史导入路径；当前模块拆分后尚未适配。
from learning_scratch.foundation_f1_dense_gqa_candidate import dense_gqa_candidate


class CausalGQAAttentionCandidate(nn.Module):
    """F2 学习用 attention 外壳：负责投影、调用 backend 与输出投影。"""
    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        layer_id: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.layer_id = layer_id
        
        # TODO: 旧版四个投影使用内置 Linear；核对自定义 Linear 和官方 MHA 权重形状。
        self.q_proj = nn.Linear(
            in_features=self.d_model,
            out_features=self.n_q_heads * self.head_dim,
            bias=False
        )
        self.k_proj = nn.Linear(
            in_features=self.d_model,
            out_features=self.n_kv_heads * self.head_dim,
            bias=False
        )
        self.v_proj = nn.Linear(
            in_features=self.d_model,
            out_features=self.n_kv_heads * self.head_dim,
            bias=False
        )        
        self.o_proj = nn.Linear(
            in_features=self.n_q_heads * self.head_dim,
            out_features=self.d_model,
            bias=False
        )


    def forward(
            self, 
            x_attn: torch.Tensor,
            *,
            return_aux: bool = False
    ):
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

        # TODO: 旧实现是 GQA 且无 RoPE；核对普通 MHA 及 RoPE 两个测试。
        result = dense_gqa_candidate(
            q=q,
            k=k,
            v=v,
            causal=True,
            return_lse=return_aux,
            return_aux=return_aux,
        )

        # [B,T,Hq,D] -> [B,T,Hq*D]
        output = result.output.reshape(
            batch_size,
            sequence_length,
            self.n_q_heads * self.head_dim,
        )

        # [B,T,Hq*D] -> [B,T,D]
        attn_out = self.o_proj(output)

        aux: dict[str, torch.Tensor] = {}

        if return_aux:
            if result.lse is not None:
                aux[f"layer_{self.layer_id}.main_lse"] = result.lse
            for name, value in result.aux.items():
                aux[f"layer_{self.layer_id}.{name}"] = value

        # TODO: 旧返回值包含 aux；检查官方 adapter 的 Tensor 输出合同。
        return attn_out, aux
