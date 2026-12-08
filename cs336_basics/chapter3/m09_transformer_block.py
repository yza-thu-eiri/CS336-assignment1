# 09 — Transformer Block | Assignment 1, Version 26.0.3, §3.5
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_transformer_block
# 学生复习残差流并确认计算顺序；AI 组装子模块，作为复习参考。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# Pre-Norm + residual 前向直接使用历史 TinyGPT Block；来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase3_cs336_mini_lm/final_artifact/mini_lm_template/mini_lm/model.py#L54-L65
# 保留旧属性 ln1、ln2、sa、ffwd；adapter 可自行处理权重名。

"""
Problem (transformer_block) — 3 分 | §3.4、§3.5, pp.19–26

题目背景
本次采用 Pre-Norm Transformer Block，含两个串联的子层：
    y = x + MultiHeadSelfAttention(RMSNorm_1(x))
    z = y + FFN(RMSNorm_2(y))
FFN 为 SwiGLU。残差流不在加法后额外归一化。
Attention 必须支持 causal masking 和 RoPE。

交付要求
实现 torch.nn.Module 的 TransformerBlock。
本骨架接口：
    TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta)
    forward(x) -> Tensor
d_model 为输入/输出隐藏维度，num_heads 为注意力头数，
d_ff 为 FFN 内维，max_seq_len 与 theta 为 RoPE 配置。
输入 (B,T,d_model)，输出同形状。
组装 m03 RMSNorm（两个不同的 gain）、m08 MHA（含 RoPE）
和 m04 SwiGLU；不再使用旧 LayerNorm/GELU。
保留历史 TinyGPT 的 ln1/ln2/sa/ffwd 属性及前向残差运算。

复习任务
09-A：理解两个独立的 RMSNorm、MHA 和 SwiGLU 的构造及接口。
注意第二次归一化的输入是第一次残差相加后的完整 residual stream。
整个 Pre-Norm residual 前向计算已保留，无须重写。

验收
tests/adapters.py::run_transformer_block(d_model, num_heads, d_ff,
    max_seq_len, theta, weights, in_features)
官方 weights 包括 attn.{q_proj,k_proj,v_proj,output_proj}.weight、
ln1.weight、ln2.weight、ffn.{w1,w2,w3}.weight。
你的内部属性名称可以不同，但 adapter 必须正确映射这些权重。
命令：uv run pytest -k test_transformer_block

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
本文件为复习参考；官方 adapter 尚未完成。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn

from .m03_rmsnorm import RMSNorm
from .m04_swiglu import FeedForward
from .m08_multihead_self_attention import CausalMultiHeadSelfAttention


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.sa = CausalMultiHeadSelfAttention(
            d_model, num_heads, max_seq_len=max_seq_len, theta=theta
        )
        self.ln2 = RMSNorm(d_model)
        self.ffwd = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
