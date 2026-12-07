# 09 — Transformer Block | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_transformer_block
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# Pre-Norm + residual 前向直接使用历史 TinyGPT Block；来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase3_cs336_mini_lm/final_artifact/mini_lm_template/mini_lm/model.py#L54-L65
# 保留旧属性 ln1、ln2、sa、ffwd；adapter 可自行处理权重名。

import torch
from torch import nn


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float):
        super().__init__()
        # [MASK 09-A] 把旧 LayerNorm、Attention、FFN 替换为本人完成的 m03、m08、m04；确保 RoPE 配置和权重加载合同。
        raise NotImplementedError("09-A")

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
