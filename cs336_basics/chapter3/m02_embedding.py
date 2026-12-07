# 02 — Embedding | Assignment 1, Version 26.0.3, §3.3.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_embedding
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 尚无独立的 Embedding 实现；旧代码直接调用 nn.Embedding。
# TODO: 核对教材的参数注册、词表维度、索引输入、初始化与 device/dtype 要求。
# TODO: 完成自定义 Embedding 和 run_embedding。

#         self.token_embedding = nn.Embedding(vocab_size, d_model)
#         tok_emb = self.token_embedding(input_ids)
