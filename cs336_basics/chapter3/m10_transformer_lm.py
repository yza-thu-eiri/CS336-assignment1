# 10 — Transformer LM | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_transformer_lm
# 学生复习并确认模型结构；AI 补充模块构造与接口，作为复习参考。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 保留旧 F3 LM 的输入检查、token embedding、层循环、最终 norm 和 logits 计算；移除旧 loss/aux 数据类。
# 保留历史属性 token_embedding、blocks、final_norm、lm_head、max_seq_len；adapter 负责合同。

"""
Problem (transformer_lm) — 3 分 | §3.1、§3.5, pp.13–14、26–27

题目背景
完整 decoder-only Transformer LM 的前向顺序为：
token IDs → token embedding → num_layers 个 Pre-Norm Block
→ final RMSNorm → LM head → logits。
位置编码使用 Block 中 Attention 的 RoPE，不沿用绝对位置 embedding。
LM head 返回未经 Softmax 的词表 logits；本题不包含 loss 或生成循环。

交付要求
实现 torch.nn.Module 的 TransformerLM。
本骨架接口：
    TransformerLM(vocab_size, context_length, d_model, num_layers,
                  num_heads, d_ff, rope_theta)
    forward(input_ids: torch.Tensor) -> torch.Tensor
vocab_size 为词表大小；context_length 为最大上下文长度；
num_layers 为 Block 数；其余参数与子模块一致。
输入 (B,T) 的整数 token IDs，T 不超过 context_length。
Embedding 和 Block 输出 (B,T,d_model)；
最终输出 (B,T,vocab_size) 的 logits。
使用 m02 Embedding、m09 Block、m03 RMSNorm、m01 Linear。
每层拥有自己的可学习参数；官方 adapter 提供分别命名的
token_embeddings.weight 和 lm_head.weight，必须能加载两组指定权重。
支持实际序列长度小于配置的 context_length。

复习任务
理解 ModuleList 注册各层参数、独立 Embedding/LM head 权重、
RoPE 在 Block 内部应用、最终 RMSNorm 与 logits 输出。
保留旧 F3 的输入检查、token embedding 调用、层循环、归一化及 logits 计算。

验收
tests/adapters.py::run_transformer_lm(vocab_size, context_length,
    d_model, num_layers, num_heads, d_ff, rope_theta, weights, in_indices)
官方权重键包括 token_embeddings.weight、各 layers.i.*（同 m09）、
ln_final.weight、lm_head.weight。通过 adapter 加载权重并返回 logits。
命令：uv run pytest -k test_transformer_lm
涵盖完整序列及截短序列 test_transformer_lm_truncated_input。

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
本文件为复习参考；官方 adapter 尚未完成。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn

from .m01_linear import Linear
from .m02_embedding import Embedding
from .m03_rmsnorm import RMSNorm
from .m09_transformer_block import TransformerBlock


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float):
        super().__init__()
        self.max_seq_len = context_length
        self.token_embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids 必须是 [B,T]")
        _, sequence_length = input_ids.shape
        if sequence_length > self.max_seq_len:
            raise ValueError("sequence 长度超过 max_seq_len")

        # 计算tok emb, B,T,d-model
        tok_emb = self.token_embedding(input_ids)

        # 位置编码由每个 Block 内的 Attention 负责。
        x = tok_emb

        for block in self.blocks:
            x = block(x)

        # 准备输出
        x = self.final_norm(x)
        # B,T,D-MODEL => B,T,VOCAB-SIZE
        logits = self.lm_head(x)
        return logits
