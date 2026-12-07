# 07 — Scaled Dot-Product Attention | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k 'test_scaled_dot_product_attention or test_4d_scaled_dot_product_attention'
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 更直接的历史计算来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase3_cs336_mini_lm/lessons/lesson_08.py#L34-L41
# 保留旧 score/scaling 和 value 聚合两行；删除 GQA 专属 reshape、LSE 和 aux。

import torch


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5) # BTH @ BHT => BTT

    # [MASK 07-A] 将旧固定因果 mask 改为官方 optional 外部布尔 mask，兼容测试中的 batch 维度；得到 score_masked。
    raise NotImplementedError("07-A")

    # [MASK 07-B] 用 m06 的本人 Softmax 获得 attention_weights。
    raise NotImplementedError("07-B")

    out = attention_weights @ v
    return out
