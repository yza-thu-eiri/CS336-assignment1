# 03 — RMSNorm | Assignment 1, Version 26.0.3, §3.4.1
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_rmsnorm
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史代码为 LayerNorm，不是 RMSNorm；独立实现留空。

"""
Problem (rmsnorm) — 1 分 | §3.4.1, pp.19–20

题目背景
本次 Transformer 使用 Pre-Norm 结构，但归一化选用 RMSNorm，
而不是原始 Transformer 的 LayerNorm。
RMSNorm 对每个位置的激活向量 a（长度 d_model）进行缩放：
    RMS(a) = sqrt((1/d_model) * sum_i(a_i^2) + eps)
    RMSNorm(a)_i = a_i / RMS(a) * g_i
g_i 为可学习的 gain，共 d_model 个；不减去均值。
教材规定 gain 初始为全 1。

交付要求
实现继承 torch.nn.Module 的 RMSNorm 类：
    __init__(d_model: int, eps: float = 1e-5, device=None, dtype=None)
    forward(x: torch.Tensor) -> torch.Tensor
gain 形状 (d_model,)；eps 默认 1e-5。
输入典型形状 (batch_size, sequence_length, d_model)，
输出与输入形状相同；官方 adapter 允许任意前导维度。
归一化前将输入转为 torch.float32，避免平方运算溢出；
最后将结果转回原输入 dtype。参数遵守 device/dtype。
不得使用内置 RMSNorm 或 LayerNorm 代替。

MASK 任务
03-A：注册可学习 gain，保存 eps，并完成初始化。
03-B：根据公式进行 RMSNorm，满足精度和形状合同。
旧 Transformer 使用 LayerNorm，不能原样迁移。

验收
tests/adapters.py::run_rmsnorm(d_model, eps, weights, in_features)
使用指定 gain 返回归一化结果，比较官方快照。
命令：uv run pytest -k test_rmsnorm

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        # [MASK 03-A] 建立 RMSNorm 的可学习参数及 epsilon。
        raise NotImplementedError("03-A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [MASK 03-B] 完成教材要求的 RMSNorm 与 dtype 处理。
        raise NotImplementedError("03-B")
