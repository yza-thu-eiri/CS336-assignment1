# 06 — Softmax | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k test_softmax_matches_pytorch
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F1 调用 torch.softmax；独立的稳定 Softmax 留空。

import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # [MASK 06-A] 按 §3.4.4 实现指定维度的稳定 Softmax，保持输入形状。
    raise NotImplementedError("06-A")
