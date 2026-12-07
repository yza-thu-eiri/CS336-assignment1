from typing import Any
import torch
from torch import nn 
from dataclasses import dataclass, field
import torch.nn.functional as F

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

        self.token_embedding = nn.Embedding(vocab_size, d_model)

        self.position_embedding = nn.Embedding(max_seq_len, d_model)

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

        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            in_features=d_model,
            out_features=vocab_size,
            bias=False
            )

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
