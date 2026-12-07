# 07 — Scaled Dot-Product Attention | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k 'test_scaled_dot_product_attention or test_4d_scaled_dot_product_attention'
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 保留既有 score、scaling、mask、概率与 value 聚合的计算逻辑；GQA 专属形状及返回合同待核对。
# TODO: 完成 run_scaled_dot_product_attention。

import torch
from torch import Tensor

# TODO: 历史 MSA 专属依赖与返回合同；当前作业尚未适配。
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

    # TODO: 旧输入布局为 [B,T,H,D]；核对官方 Q/K/V 及任意 leading dimensions 合同。
    batch_size, sequence_length, query_heads, d_head = q.shape
    _, _, kv_groups, _ = k.shape

    group_q_size = query_heads // kv_groups

    # B, T, Hkv, G, D -> B, Hkv, G, T, D
    q = q.reshape(batch_size, sequence_length, kv_groups, group_q_size, d_head).permute(0, 2, 3, 1, 4)

    # B, T, Hkv, D -> B, T, Hkv, 1, D -> B, Hkv, 1, D, T
    k = k.unsqueeze(3).permute(0, 2, 3, 4, 1)

    # B, Hkv, G, T_query, T_key
    qk_score = q @ k / d_head ** 0.5

    # TODO: 旧接口只有 causal 开关；官方还需要外部布尔 mask（包括 4D 测试）。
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
    # TODO: 需要使用本人实现的 Softmax；此处是历史 PyTorch 调用。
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

    # TODO: 官方 SDPA adapter 要求 Tensor，而不是 MSA AttentionOutput。
    return AttentionOutput(
        output=output,
        lse=lse,
        aux=aux,
    )
