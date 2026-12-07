# 04 — SwiGLU FFN | Assignment 1, Version 26.0.3, §3.4.2
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k 'test_swiglu or test_silu_matches_pytorch'
# 历史实现中的相容部分保留；[MASK] 是本人独立完成的差异。
# 尚未运行 CS336 测试。完成后自行连接官方 adapters。
# 旧 F3 保留构造参数保存及 FFN 调用框架；GELU、bias、dropout 及旧投影全部移出。

"""
Problem (positionwise_feedforward) — 2 分 | §3.4.2, pp.21–22

题目背景
旧 FFN 使用两次线性变换及 ReLU/GELU。新架构采用 SiLU 与
GLU 门控结合的 SwiGLU，并去掉线性变换的 bias。
    SiLU(x) = x * sigmoid(x)
    FFN(x) = W2 (SiLU(W1 x) ⊙ (W3 x))
⊙ 表示逐元素乘法。位置之间独立计算，输入与输出最后一维都是 d_model。
W1、W3 形状 (d_ff, d_model)；W2 形状 (d_model, d_ff)。

交付要求
实现 SwiGLU FFN；本练习骨架接口：
    FeedForward(d_model: int, d_ff: int)
    forward(x: torch.Tensor) -> torch.Tensor
    silu(x: torch.Tensor) -> torch.Tensor
FFN 输入 (..., d_model)，输出 (..., d_model)。
模型配置通常选 d_ff 约为 (8/3)*d_model，取邻近的 64 的倍数；
模块应使用传入的 d_ff，以兼容测试给定权重。
线性变换使用 m01 的自定义无 bias Linear，不沿用旧 GELU/Dropout。
教材允许用 torch.sigmoid 实现 SiLU；不得使用 nn.SiLU 或 F.silu。

MASK 任务
04-A：建立满足三组权重形状的 FFN 参数结构。
04-B：按照 SwiGLU 定义完成前向，取代旧 FFN 的两投影 GELU 路径。
04-C：独立实现 SiLU，输入、输出形状一致。
保留了历史 F3 的构造参数及 Module 组织方式。

验收
tests/adapters.py::run_swiglu(d_model, d_ff, w1_weight, w2_weight,
                             w3_weight, in_features)
tests/adapters.py::run_silu(in_features)
命令：uv run pytest -k 'test_swiglu or test_silu_matches_pytorch'

共同约束（Assignment 1 §1）
除允许的 nn.Parameter、nn.Module/容器及教材明确许可的初始化等外，
不使用 torch.nn / torch.nn.functional 的现成组件替代题目实现。
仅填本文件 MASK；完成对应官方 adapter 后运行测试。
每份文件可独立阅读；集成模块仍依赖已完成的前置模块。
"""

import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        # [MASK 04-A] 按 §3.4.2 建立所需的无 bias 投影，并核对 d_ff 要求。
        raise NotImplementedError("04-A")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [MASK 04-B] 完成 SwiGLU 前向计算；旧 GELU 路径与目标不一致。
        raise NotImplementedError("04-B")


def silu(x: torch.Tensor) -> torch.Tensor:
    # [MASK 04-C] 完成独立 SiLU，满足 test_silu_matches_pytorch。
    raise NotImplementedError("04-C")
