# 01 — Linear & Parameter Initialization | Assignment 1, Version 26.0.3, §3.3.1–3.3.2
# 历史来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase1_training_principle/03_micrograd_rewrite.py
# 验收: uv run pytest -k test_linear
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史 Micrograd 为标量计算；旧张量级模型调用内置 Linear。没有可原样迁移的自定义张量级 Linear。

import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        # [MASK 01-A] 按 §3.3.1–3.3.2 创建、注册并初始化权重，处理 device/dtype。
        raise NotImplementedError("01-A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [MASK 01-B] 实现官方要求的批量线性变换，使用存储的 W，不含 bias。
        raise NotImplementedError("01-B")
