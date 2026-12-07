# 09 — Transformer Block | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_transformer_block
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 历史 Pre-Norm 与 residual 主体保留。FFN 已拆分至 m04_swiglu.py，原依赖路径及接口未适配。
# TODO: 完成 run_transformer_block。

from torch import nn
import torch

from learning_scratch.foundation_f2_attention_candidate import CausalGQAAttentionCandidate


class TransformerBlockCandidate(nn.Module):
    def __init__(
            self, 
            d_model: int,
            d_ff: int,
            n_q_heads: int,
            n_kv_heads: int,
            layer_id: int,
            dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.layer_id = layer_id

        # TODO: 两处旧 LayerNorm 与官方 RMSNorm 不同。
        self.ln1 = nn.LayerNorm(
            normalized_shape=self.d_model
        )
        # TODO: 旧 GQA 模块及接口需要与本次 MHA/RoPE 对照。
        self.attn = CausalGQAAttentionCandidate(
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            layer_id=self.layer_id,
        )
        self.ln2 = nn.LayerNorm(
            normalized_shape=self.d_model
        )
        # TODO: 旧 FFN 已拆到 m04_swiglu.py；其类名、依赖及架构待本人调整。
        self.ffn = FeedForwardCandidate(
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        attn_out, aux = self.attn(
            self.ln1(x), 
            return_aux=return_aux
        )
        x = x + attn_out

        ffn_out = self.ffn(self.ln2(x))
        x = x + ffn_out

        # TODO: 保留 residual 逻辑；检查官方 adapter Tensor 输出要求。
        return x, aux


