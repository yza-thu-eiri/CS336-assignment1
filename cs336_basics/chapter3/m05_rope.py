# 05 — RoPE | Assignment 1, Version 26.0.3, §3.4.3
# 历史来源: https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py
# 验收: uv run pytest -k test_rope
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 历史 Tiny LM 使用绝对位置 embedding，不满足 RoPE 要求；尚未找到独立历史 RoPE 实现。
# TODO: 核对 RotaryPositionalEmbedding、token_positions、任意 batch 维度及 buffer 要求。
# TODO: 完成 RoPE 和 run_rope。

#         self.position_embedding = nn.Embedding(max_seq_len, d_model)
#         x = tok_emb + pos_emb
