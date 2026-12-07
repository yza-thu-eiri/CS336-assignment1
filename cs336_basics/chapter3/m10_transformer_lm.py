# 10 — Transformer LM | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_transformer_lm
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 保留完整旧 LM 的层组织与 forward 主体；核对 context_length、num_layers、RoPE、权重命名及 logits 合同。
# TODO: 完成 run_transformer_lm（包含 truncated input 测试）。

from typing import Any
import torch
from torch import nn 
from dataclasses import dataclass, field
import torch.nn.functional as F

# TODO: 历史导入路径；当前模块拆分后尚未适配。
from learning_scratch.foundation_f3_feedforward_candidate import TransformerBlockCandidate


@dataclass
class LMOutputCandidate:
    logits: torch.Tensor
    loss: torch.Tensor | None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


class TinyCausalLMCandidate(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            max_seq_len: int,
            d_model: int,
            n_layers: int,
            d_ff: int,
            n_q_heads: int,
            n_kv_heads: int,
            dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads

        # TODO: 旧版内置 Embedding 与绝对位置 embedding 不符合本次架构。
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # TODO: 保留层组织，检查本次 Block 接口及 state_dict 对应关系。
        self.blocks = nn.ModuleList(
            [
                TransformerBlockCandidate(
                    d_model=d_model,
                    d_ff=d_ff,
                    n_q_heads=n_q_heads,
                    n_kv_heads=n_kv_heads,
                    layer_id=layer_id,
                    dropout=dropout,
                )
                for layer_id in range(n_layers)
            ]
        )

        # TODO: 旧版 LayerNorm 与官方 RMSNorm 不同；LM Head 仍调用内置 Linear。
        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            in_features=d_model,
            out_features=vocab_size,
            bias=False
            )

        # TODO: 旧版权重共享；核对官方分别提供 token_embeddings.weight 与 lm_head.weight 的合同。
        self.lm_head.weight = self.token_embedding.weight

    def forward(
            self, 
            input_ids: torch.Tensor,
            labels: torch.Tensor | None = None,
            *,
            return_aux: bool = False,
    ) -> LMOutputCandidate:

        if input_ids.ndim != 2:
            raise ValueError("input_ids 必须是 [B,T]")
        _, sequence_length = input_ids.shape
        if sequence_length > self.max_seq_len:
            raise ValueError("sequence 长度超过 max_seq_len")

        # 计算tok emb, B,T,d-model
        tok_emb = self.token_embedding(input_ids)

        # 计算 pos emb, T,d-model
        # TODO: 旧绝对位置编码；本次位置编码在 attention 中处理。
        pos_emb = self.position_embedding(
            torch.arange(
                sequence_length,
                device=input_ids.device
            )
        )

        # 得到X, B,T,d-model
        x = tok_emb + pos_emb

        # 开始逐层计算
        aux: dict[str, torch.Tensor] = {}
        for block in self.blocks:
            x, block_aux = block(x, return_aux=return_aux)
            aux.update(block_aux)

        # 准备输出
        x = self.final_norm(x)
        # B,T,D-MODEL => B,T,VOCAB-SIZE
        logits = self.lm_head(x)


        # TODO: 旧模型包含交叉熵与 LMOutputCandidate；本章 adapter 要求 logits，loss 属于后续章节。
        loss = None 
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels 必须与 input_ids 同形状")
            # B,T,VOCAB-SIZE => B*T,VOCAB-SIZE
            flat_logits = logits.flatten(0, 1)
            # B,T => B*T
            flat_labels = labels.flatten(0, 1)
            loss = F.cross_entropy(
                input=flat_logits,
                target=flat_labels,
            )

        return LMOutputCandidate(
            logits=logits,
            loss=loss,
            aux=aux,
        )
