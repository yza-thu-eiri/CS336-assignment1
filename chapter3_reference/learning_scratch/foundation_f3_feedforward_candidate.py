
from torch import nn
import torch

from learning_scratch.foundation_f2_attention_candidate import CausalGQAAttentionCandidate


class FeedForwardCandidate(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        self.up_proj = nn.Linear(
            in_features=self.d_model,
            out_features=self.d_ff,
            bias=True
        )

        self.down_proj = nn.Linear(
            in_features=self.d_ff,
            out_features=self.d_model,
            bias=True
        )

        self.gelu = nn.GELU()

        self.dropout = nn.Dropout(p=dropout)


    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:

        hidden = self.up_proj(x)
        hidden = self.gelu(hidden)
        output = self.down_proj(hidden)
        output = self.dropout(output)
        
        return output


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

        self.ln1 = nn.LayerNorm(
            normalized_shape=self.d_model
        )
        self.attn = CausalGQAAttentionCandidate(
            d_model=self.d_model,
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            layer_id=self.layer_id,
        )
        self.ln2 = nn.LayerNorm(
            normalized_shape=self.d_model
        )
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

        return x, aux


