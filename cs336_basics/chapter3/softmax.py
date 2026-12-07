# 06 — Softmax | Assignment 1, Version 26.0.3, §3.4.4
# 历史来源: chapter3_reference/learning_scratch/foundation_f1_dense_gqa_candidate.py
# 验收: uv run pytest -k test_softmax_matches_pytorch
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 旧 GQA 使用 PyTorch Softmax；尚未找到独立的数值稳定 Softmax 实现。
# TODO: 核对官方指定归一化维度、减最大值与输出形状要求。
# TODO: 完成独立 Softmax 和 run_softmax。

#     prob = torch.softmax(
#         input=masked_score,
#         dim=-1,
#     )
#
