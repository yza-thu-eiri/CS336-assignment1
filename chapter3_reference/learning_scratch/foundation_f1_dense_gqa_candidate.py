import torch
from torch import Tensor

from msa_lab.backends.base import AttentionOutput

def dense_gqa_candidate(
    q: Tensor,  # [B,T,Hq,D]
    k: Tensor,  # [B,T,Hkv,D]
    v: Tensor,  # [B,T,Hkv,D]
    *,
    causal: bool = True,
    return_lse: bool = False,
    return_aux: bool = False,
) -> AttentionOutput:

    batch_size, sequence_length, query_heads, d_head = q.shape
    _, _, kv_groups, _ = k.shape

    group_q_size = query_heads // kv_groups

    # B, T, Hkv, G, D -> B, Hkv, G, T, D
    q = q.reshape(batch_size, sequence_length, kv_groups, group_q_size, d_head).permute(0, 2, 3, 1, 4)

    # B, T, Hkv, D -> B, T, Hkv, 1, D -> B, Hkv, 1, D, T
    k = k.unsqueeze(3).permute(0, 2, 3, 4, 1)

    # B, Hkv, G, T_query, T_key
    qk_score = q @ k / d_head ** 0.5

    if causal:
        # [T, 1] >= [1, T]：每个 query 只能读取过去和当前位置的 key。
        query_idx = torch.arange(sequence_length, device=q.device)[:, None]
        key_idx = torch.arange(sequence_length, device=q.device)[None, :]

        # valid_mask[tq, tk] 表示 query tq 是否可读取 key tk。
        valid_mask = query_idx >= key_idx

        # B, Hkv, G, T_query, T_key
        masked_score = qk_score.where(
            condition=valid_mask,
            other=float("-inf"),
        )
    else:
        masked_score = qk_score

    lse = None
    if return_lse:
        # B, Hkv, G, T_query
        lse = torch.logsumexp(
            input=masked_score,
            dim=-1,
        )

    # B, Hkv, G, T_query, T_key
    prob = torch.softmax(
        input=masked_score,
        dim=-1,
    )

    # [B,T,Hq,D] = [B,Hkv,G,T_query,D] = [B,Hkv,G,T_query,T_key] @ [B,T,Hkv,1, D]->[B,Hkv,1,T,D]
    output = prob @ v.unsqueeze(3).permute(0, 2, 3, 1, 4)

    # [B,T,Hq,D] = [B,Hkv,G,T_query,D]->[B,Tq,Hkv,G,D]
    output = output.permute(0, 3, 1, 2, 4).flatten(
        start_dim=2,
        end_dim=3,
    )

    if lse is not None:
        # [B,Hkv,G,T_query] -> [B,Hq,T_query] -> [B,Tq,Hq]
        lse = lse.flatten(
            start_dim=1,
            end_dim=2,
        ).permute(0, 2, 1)

    aux: dict[str, Tensor] = {}
    if return_aux:
        # 与当前 dense backend 保持同一机械 aux 合同；它不参与 attention 数学。
        aux["backend_code"] = torch.tensor(0, device=q.device, dtype=torch.int32)

    return AttentionOutput(
        output=output,
        lse=lse,
        aux=aux,
    )
