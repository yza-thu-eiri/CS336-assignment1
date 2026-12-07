# 11 — Transformer LM Resource Accounting（5 分）

来源：CS336 Assignment 1, Version 26.0.3, §3.5, pp.27–28。

## 题目背景

通过参数量、权重内存与 FLOPs 核算，理解 Transformer 的计算和内存开销。按教材，矩阵乘法是前向主要计算成本。首先列出一次前向中的全部矩阵乘法，然后计算其 FLOPs。对于形状 (m,n) 与 (n,p) 的矩阵相乘，教材采用 2mnp FLOPs 的计算规则。

使用本次作业的模型架构：token embedding、无 bias 的 Q/K/V/O 投影、RoPE、两次 RMSNorm、SwiGLU（3 个权重矩阵）、num_layers 个 Pre-Norm Block、final RMSNorm、独立的 LM head。以教材架构为准，不沿用历史 GQA、GELU 或权重共享配置。只核算题目要求的矩阵乘法 FLOPs，不主动加入训练反向、优化器、缓存等额外问题。

## (a) GPT-2 XL 形状的参数量与权重内存

| 参数 | 数值 |
|---|---:|
| vocab_size | 50,257 |
| context_length | 1,024 |
| num_layers | 48 |
| d_model | 1,600 |
| num_heads | 25 |
| d_ff | 4,288 |

问题：该模型有多少可训练参数？假设每个参数均用单精度浮点数存储，仅加载权重需要多少内存？

交付：1–2 句话。**[MASK 11-A]**

## (b) 一次前向的矩阵乘法 FLOPs

输入序列包含 context_length 个 token。列出 GPT-2 XL 形状模型前向中需要执行的矩阵乘法，并给出其 FLOPs 总量。

交付：矩阵乘法清单（附描述）及总 FLOPs。**[MASK 11-B]**

## (c) 主导计算的组件

依据上题，指出模型哪些部分消耗最多 FLOPs。

交付：1–2 句话。**[MASK 11-C]**

## (d) 改变模型规模

对以下三种模型重复上述分析。沿用本次架构和教材的其他配置；d_ff 按约 8/3 × d_model 并取邻近 64 的倍数确定。

| 模型 | num_layers | d_model | num_heads |
|---|---:|---:|---:|
| GPT-2 small | 12 | 768 | 12 |
| GPT-2 medium | 24 | 1024 | 16 |
| GPT-2 large | 36 | 1280 | 20 |

问题：随着模型规模增大，各组件在总 FLOPs 中的占比如何变化？

交付：每种模型的组件 FLOPs 占比，以及 1–2 句话解释变化。**[MASK 11-D]**

## (e) 改变上下文长度

保持 GPT-2 XL 的其他参数不变，将 context_length 增至 16,384。

问题：一次前向的总 FLOPs 如何变化？各组件的相对 FLOPs 贡献如何变化？

交付：1–2 句话。**[MASK 11-E]**

## 验收

本题为书面题，无 pytest。将上述五项独立完成；无需新增 Python 算子或额外性能实验。
