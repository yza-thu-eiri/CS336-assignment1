# Chapter 3 — 旧代码复习与针对性改进

教材：CS336 Assignment 1, Spring 2026, Version 26.0.3, §3.3–3.5（pp. 17–28）。

目标：复用本人已有学习经验和历史实现；仅针对本次教材的差异进行独立实现。遵守 AGENTS.md：本文件只记录来源、静态检查和待复习项，不提供新实现，不修改作业代码或测试。

## 历史代码索引

- [Micrograd：Neuron / Layer](https://github.com/yza-thu-eiri/Infra/blob/master/phase1_training_principle/03_micrograd_rewrite.py#L101-L125)：标量线性变换及参数管理，含 bias 和 tanh，均匀初始化。
- [Karpathy 风格 TinyGPT：最终模型](https://github.com/yza-thu-eiri/Infra/blob/master/phase3_cs336_mini_lm/final_artifact/mini_lm_template/mini_lm/model.py)：内置 Linear、Embedding、LayerNorm；手写单头 Attention；ReLU FFN；Pre-Norm 残差结构；绝对位置编码。
- [MSA Dense GQA 学习实现](https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f1_dense_gqa_candidate.py)：SDPA 数学主线、因果掩码、张量布局及输出聚合。
- [MSA Attention 学习实现](https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f2_attention_candidate.py)：Q/K/V 投影、多头布局、输出投影。
- [MSA FFN 与 Block 学习实现](https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_feedforward_candidate.py)：GELU FFN、Pre-Norm、Residual。
- [MSA Tiny LM 学习实现](https://github.com/yza-thu-eiri/msa-lab/blob/494eb5390d87de3fedc2800cb1e76d92fa18f19f/learning_scratch/foundation_f3_tiny_lm_candidate.py)：完整模型组织、ModuleList、Embedding、Final Norm、LM Head。
- [MSA masked dense GQA](https://github.com/yza-thu-eiri/msa-systems-lab/blob/main/src/msa_lab/reference/masked_dense.py)：额外的历史 attention 参考。
- [MSA 初始化](https://github.com/yza-thu-eiri/msa-systems-lab/blob/main/src/msa_lab/model/initialization.py)：历史模型初始化，非本次指定截断正态方案。

## 模块检查清单

| 状态 | 模块 | 历史实现与待核对差异 | 官方测试筛选 |
|---|---|---|---|
| [ ] | 01 Linear / Initialization | Micrograd 已手写标量运算；TinyGPT 使用内置 Linear。核对参数注册、权重方向、无 bias、截断正态初始化和接口。 | test_linear |
| [ ] | 02 Embedding | 旧模型调用内置 Embedding；核对自定义模块要求。 | test_embedding |
| [ ] | 03 RMSNorm | 已检查旧模型为 LayerNorm；核对 RMSNorm、gain 与 dtype 要求。 | test_rmsnorm |
| [ ] | 04 SwiGLU | 历史 FFN 为 ReLU 或 GELU，部分含 bias/dropout；核对 SwiGLU 与 SiLU 的官方定义。 | test_swiglu / test_silu_matches_pytorch |
| [ ] | 05 RoPE | 已有理论学习；尚未找到独立旧实现，旧模型采用绝对位置编码。 | test_rope |
| [ ] | 06 Softmax | 旧实现调用 PyTorch softmax；核对指定维度和数值稳定性要求。 | test_softmax_matches_pytorch |
| [ ] | 07 SDPA | F1 已手写核心矩阵计算；核对张量布局、外部 mask、softmax 依赖与输出接口。 | test_scaled_dot_product_attention / test_4d_scaled_dot_product_attention |
| [ ] | 08 MHA | F2 已有 GQA 投影与多头处理；核对 MHA、RoPE、Linear 依赖和接口。 | test_multihead_self_attention（含 RoPE 版本） |
| [ ] | 09 Transformer Block | F3 已有 Pre-Norm 和 Residual；核对子模块及接口差异。 | test_transformer_block |
| [ ] | 10 Transformer LM | F3 Tiny LM 已有完整模型；核对绝对位置编码、权重共享、loss 与输出接口。 | test_transformer_lm（含 truncated input） |
| [ ] | 11 Resource Accounting | 已有资源分析经验，按教材题目独立计算。 | 书面题 |

## 执行方式

逐个模块阅读教材和本人历史代码；由本人复制所需历史实现、进行修改并连接 tests/adapters.py；以官方测试结果为验收依据。不引入额外性能优化或未确认的 corner case。

已检查 tests/test_model.py 和 tests/test_nn_utils.py。本清单是静态审阅，不代表旧实现已通过 CS336 测试。历史实现现已按模块整理到 `cs336_basics/chapter3/`，模块文件使用 `m01_` 至 `m10_` 编号，差异以 TODO 标记。尚未执行任何 Chapter 3 测试。

## 工作文件

- 01 — [m01_linear.py](cs336_basics/chapter3/m01_linear.py)
- 02 — [m02_embedding.py](cs336_basics/chapter3/m02_embedding.py)
- 03 — [m03_rmsnorm.py](cs336_basics/chapter3/m03_rmsnorm.py)
- 04 — [m04_swiglu.py](cs336_basics/chapter3/m04_swiglu.py)
- 05 — [m05_rope.py](cs336_basics/chapter3/m05_rope.py)
- 06 — [m06_softmax.py](cs336_basics/chapter3/m06_softmax.py)
- 07 — [m07_scaled_dot_product_attention.py](cs336_basics/chapter3/m07_scaled_dot_product_attention.py)
- 08 — [m08_multihead_self_attention.py](cs336_basics/chapter3/m08_multihead_self_attention.py)
- 09 — [m09_transformer_block.py](cs336_basics/chapter3/m09_transformer_block.py)
- 10 — [m10_transformer_lm.py](cs336_basics/chapter3/m10_transformer_lm.py)

11 — Resource Accounting：教材书面题，无 Python 模块。

## MASK 练习版

已将工作文件改为按官方模块接口组织的填空版本。不再保留明显不符合目标的旧执行路径；已实现的相容计算保留，改动区域用 `[MASK 模块-字母]` 和 `raise NotImplementedError` 标记。尚未通过测试。01–06 未找到完全相容的独立旧算子，主要由本人填空；07 保留历史 SDPA 两次矩阵乘法与 scaling；08 保留历史投影与 head 重排；09 保留历史完整 pre-norm/residual 前向；10 保留历史 LM 输入检查、embedding、层循环与输出计算。仅提供接口骨架、旧实现摘录和差异标记，不填入新的算子实现。官方 tests/adapters.py 未改动。

## 独立阅读版

各 m01–m10 Python 文件已内嵌中文题意、数学定义、接口、形状、限制、MASK 交付与官方测试说明；无需先读本总览。11 书面题见 [m11_resource_accounting.md](cs336_basics/chapter3/m11_resource_accounting.md)。本次仅增加说明，原有执行代码和适配器均未修改。
