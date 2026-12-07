# 10 — Transformer LM | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_transformer_lm
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 保留旧 F3 LM 的输入检查、token embedding、层循环、最终 norm 和 logits 计算；移除旧 loss/aux 数据类。
# 保留历史属性 token_embedding、blocks、final_norm、lm_head、max_seq_len；adapter 负责合同。

import torch
from torch import nn


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float):
        super().__init__()
        # [MASK 10-A] 初始化模型配置和本章子模块。保留旧 ModuleList 组织思路；核对独立 embedding/LM head 权重及 RoPE 配置。
        raise NotImplementedError("10-A")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 必须是 [B,T]")
        _, sequence_length = input_ids.shape
        if sequence_length > self.max_seq_len:
            raise ValueError("sequence 长度超过 max_seq_len")

        # 计算tok emb, B,T,d-model
        tok_emb = self.token_embedding(input_ids)

        # [MASK 10-B] 调整旧绝对位置 embedding 的输入路径，得到进入 blocks 的 x。
        raise NotImplementedError("10-B")

        for block in self.blocks:
            # [MASK 10-C] 按 m09 的新接口调用每层并更新 x。
            raise NotImplementedError("10-C")

        # 准备输出
        x = self.final_norm(x)
        # B,T,D-MODEL => B,T,VOCAB-SIZE
        logits = self.lm_head(x)
        return logits
