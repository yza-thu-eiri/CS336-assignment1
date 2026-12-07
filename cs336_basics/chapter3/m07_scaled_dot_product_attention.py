# 07 — Scaled Dot-Product Attention | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k 'test_scaled_dot_product_attention or test_4d_scaled_dot_product_attention'
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 更直接的历史计算来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase3_cs336_mini_lm/lessons/lesson_08.py#L34-L41
# 保留旧 score/scaling 和 value 聚合两行；删除 GQA 专属 reshape、LSE 和 aux。

"""
Problem (scaled_dot_product_attention) — 5 分 | §3.4.4, pp.24–25

题目背景
给定 Q、K、V（均为输入而不是可学习参数），
    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V
其中 Q 形状 (..., queries, d_k)，K 为 (..., keys, d_k)，
V 为 (..., keys, d_v)，输出 (..., queries, d_v)。
... 表示批次、head 等任意前导维度。

交付要求
实现 scaled_dot_product_attention(q, k, v, mask=None) -> Tensor。
支持可选的布尔 mask，形状 (queries, keys) 或兼容分数张量的
前导批次维度；官方 4D 测试明确使用按 batch/head 区分的 mask。
True 表示允许关注，False 表示屏蔽。
被屏蔽位置的注意力概率为 0，允许位置的概率之和为 1。
依照教材，在 Softmax 前处理 mask；使用 m06 的自定义 Softmax。
不得调用 torch.nn.functional.scaled_dot_product_attention。
本函数不负责 Q/K/V 投影、不内置固定 causal 策略、不返回 LSE/aux。

MASK 任务
07-A：接受外部可选 mask；得到 score_masked，满足上述布尔语义。
07-B：调用 m06 得到 attention_weights，沿 key 维度归一化。
已保留 Infra Lesson 8 的 score、scaling 和 value 聚合计算。
原有 GQA 专属 reshape 与返回结构不属于本题。

验收
tests/adapters.py::run_scaled_dot_product_attention(Q, K, V, mask)
返回 Tensor，而不是历史 MSA AttentionOutput。
命令：uv run pytest -k test_scaled_dot_product_attention
命令：uv run pytest -k test_4d_scaled_dot_product_attention
分别覆盖三阶和四阶输入张量。

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5) # BTH @ BHT => BTT

    # [MASK 07-A] 将旧固定因果 mask 改为官方 optional 外部布尔 mask，兼容测试中的 batch 维度；得到 score_masked。
    raise NotImplementedError("07-A")

    # [MASK 07-B] 用 m06 的本人 Softmax 获得 attention_weights。
    raise NotImplementedError("07-B")

    out = attention_weights @ v
    return out
