# 04 — SwiGLU FFN | Assignment 1, Version 26.0.3, §3.4.2
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k 'test_swiglu or test_silu_matches_pytorch'
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 旧 FFN 仅保留为改造起点；核对 d_ff 约束、三组权重和 SiLU 测试。
# TODO: 完成 run_swiglu 与 run_silu。

from torch import nn
import torch


class FeedForwardCandidate(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        # TODO: 旧版内置 Linear 且 bias=True；与本次无 bias 自定义 Linear 的要求不同。
        self.up_proj = nn.Linear(
            in_features=self.d_model,
            out_features=self.d_ff,
            bias=True
        )

        self.down_proj = nn.Linear(
            in_features=self.d_ff,
            out_features=self.d_model,
            bias=True
        )

        # TODO: 旧版 GELU、Dropout 与本次 SwiGLU 架构不同。
        self.gelu = nn.GELU()

        self.dropout = nn.Dropout(p=dropout)


    def forward(
            self,
            x: torch.Tensor,
    ) -> torch.Tensor:

        # TODO: 旧版仅有两个投影；检查 SwiGLU 的三个权重与激活要求。
        hidden = self.up_proj(x)
        hidden = self.gelu(hidden)
        output = self.down_proj(hidden)
        output = self.dropout(output)
        
        return output
