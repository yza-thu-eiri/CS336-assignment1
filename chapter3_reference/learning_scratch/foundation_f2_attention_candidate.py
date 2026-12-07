import torch
from torch import nn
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

        return attn_out, aux
