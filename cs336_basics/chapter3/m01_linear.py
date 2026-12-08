# 01 — Linear & Parameter Initialization | Assignment 1, Version 26.0.3, §3.3.1–3.3.2
# 历史来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase1_training_principle/03_micrograd_rewrite.py
# 验收: uv run pytest -k test_linear
# 本轮由 AI 提供复习参考实现；不计为学生独立完成的正式作业。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 历史 Micrograd 为标量计算；旧张量级模型调用内置 Linear。没有可原样迁移的自定义张量级 Linear。

"""
Problem (linear) — 1 分 | §3.3.1–3.3.2, pp.17–18

题目背景
线性层是 Transformer 的基本构件。采用无偏置的线性变换 y = W x。
数学定义按列向量书写；在 PyTorch 中，输入的最后一维是输入特征，
前面的维度是批次维度。

交付要求
实现继承 torch.nn.Module 的 Linear 类：
    __init__(in_features, out_features, device=None, dtype=None)
    forward(x: torch.Tensor) -> torch.Tensor
in_features、out_features 分别为输入、输出的最后一维大小。
device 与 dtype 指定参数所在设备及数据类型，默认 None。
W 的形状为 (out_features, in_features)，存储 W 而非 W 的转置。
输入 (..., in_features)，输出 (..., out_features)。
不引入 bias；调用父类构造函数；使用 nn.Parameter 注册 W。
初始化：正态分布均值 0，方差 2/(in_features + out_features)，
截断区间 [-3σ, 3σ]，其中 σ 为标准差。
教材明确指定 torch.nn.init.trunc_normal_。
禁止使用 nn.Linear 或 nn.functional.linear。

复习任务
01-A：理解权重方向、初始化、参数注册和设备/精度处理。
01-B：理解任意前导批次维度的无偏置前向变换。
已提供官方推荐接口；旧 Micrograd 的标量运算不能直接作为张量级实现。

验收
tests/adapters.py::run_linear(d_in, d_out, weights, in_features)
adapter 使用给定权重运行 Linear；教材允许 Module.load_state_dict。
tests/test_model.py::test_linear 比较输出快照。
命令：uv run pytest -k test_linear
注意：快照加载外部权重，不能单独验证随机初始化是否满足教材。

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
本文件为复习参考；官方 adapter 尚未完成。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 保存 W，而非 W.T；nn.Parameter 使权重注册为可训练参数。
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )

        # 教材给定的是方差；trunc_normal_ 的 std 参数需要标准差。
        std = (2.0 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(
            self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (..., d_in) × (d_in, d_out) -> (..., d_out)
        return x @ self.weight.T
