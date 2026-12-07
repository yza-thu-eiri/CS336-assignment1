# 03 — RMSNorm | Assignment 1, Version 26.0.3, §3.4.1
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py
# 验收: uv run pytest -k test_rmsnorm
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 旧模型使用 LayerNorm，不是 RMSNorm；尚无独立旧实现。
# TODO: 核对 RMSNorm 的可学习 gain、epsilon、初始化、float32 计算及原 dtype 输出。
# TODO: 完成 RMSNorm 和 run_rmsnorm。

#         self.ln1 = nn.LayerNorm(n_embd)
#         self.ln2 = nn.LayerNorm(n_embd)
#         self.ln_f = nn.LayerNorm(config.n_embd)
