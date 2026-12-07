# 06 — Softmax | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k test_softmax_matches_pytorch
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F1 调用 torch.softmax；独立的稳定 Softmax 留空。

"""
Problem (softmax) — 1 分 | §3.4.4, pp.23–24

题目背景
Softmax 将任意一组分数转换为概率分布：
    softmax(v)_i = exp(v_i) / sum_j exp(v_j)
指数可能溢出。Softmax 对输入整体加上同一个常数保持不变。
教材要求使用减去归一化维度最大值的数值稳定形式。

交付要求
实现函数 softmax(x: torch.Tensor, dim: int) -> torch.Tensor。
dim 指定归一化维度；输出与输入同形状。
沿该维度的元素为归一化概率，总和为 1。
必须按指定维度进行最大值处理和归一化。
禁止使用 torch.softmax、Tensor.softmax 或 F.softmax 代替独立实现。

MASK 任务
06-A：完成稳定 Softmax 全部计算，并保持维度。
历史 Attention 使用 torch.softmax；没有找到独立实现。

验收
tests/adapters.py::run_softmax(in_features, dim)
tests/test_nn_utils.py::test_softmax_matches_pytorch
官方测试还检查分数整体加 100 后的结果（数值稳定性）。
命令：uv run pytest -k test_softmax_matches_pytorch

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # [MASK 06-A] 按 §3.4.4 实现指定维度的稳定 Softmax，保持输入形状。
    raise NotImplementedError("06-A")
