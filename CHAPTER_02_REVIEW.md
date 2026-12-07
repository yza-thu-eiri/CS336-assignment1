# Chapter 2 — Byte-level BPE tokenizer 学习回顾

日期：2026-12-07。主教材：Stanford CS336 Spring 2026 Assignment 1 v26.0.3，§2.1–2.7。
本记录用于复习和后续章节衔接，不替代官方作业答案。历史阶段记录见 BPE_TRAINING_HANDOFF.md，词表对照及编码实验见 data/experiments/tokenizer_experiments/sample_20261207_094511/ANALYSIS.md。

## 1. 概念主线

- Unicode code point 是字符的整数编号；UTF-8 将字符编码成变长字节序列。256 个基础 byte token 能覆盖任意 UTF-8 输入，而不必为每个 Unicode 字符建立词表条目。
- Subword tokenization 在词表容量与序列长度之间折中。BPE 不学习语义，而是利用相邻符号的统计频率。
- Training：初始化基础词表及 special token；按文档分隔符和正则 pre-tokenize；统计相邻 pair 的加权频率；选最大频率 pair（同频按字典序取较大者），进行非重叠合并，更新词表、merge 序列及计数。
- Encode：同样 pre-tokenize；从字节开始，在每个 pre-token 内按训练时的 merge rank 合并，不在输入上重新训练统计频率；最后映射为 ID。
- Decode：先将所有 ID 对应 bytes 拼接，再整体 UTF-8 decode；不能分别 decode 每个 token，因为一个 Unicode 字符可能跨 token。
- Streaming：任意 chunk 边界未必是合法 token 边界，需要保留尚不能安全处理的尾部。完整训练语料编码保留 EOT，以分隔文档。
- Storage：uint16 范围 0–65535，每个 ID 两字节；10K/32K 均适用。分批写入 raw binary，再创建标准 .npy，训练时可用 np.load(..., mmap_mode="r") 随机切片；磁盘类型不等于模型索引类型。

## 2. 自己的 BPE 训练实现与性能学习

初始版本采用 pre-token 词频表（PTT），行中保存当前 byte-token 序列和词频；pair_counts 是全局加权频率，pair_source 反向索引 pair 到受影响行及行内出现次数。放弃复杂的位置级实时增量更新，采用受影响行重构、对比新旧相邻 pair 计数的方式。V2 多进程仅加速预分词阶段，全局 merge 仍为串行。

TinyStories 2,227,753,162 bytes；10,000 vocab、9,743 merges。Python harness wall time：V1 179.039 s；V2-4 142.553 s；V2-16 95.120 s。单次实测，不是严格重复基准；GNU wall 与 Python 计时差异未解决。OWT preflight 已记录 V1、V2-4、V2-16 词表和 merges 相同。最终 V2-16 官方测试的独立报告尚未确认。

OpenWebText 11,920,511,059 bytes；32,000 vocab、31,743 merges；训练子进程成功完成，harness 41095.149 s（约 11 h 25 min）。merge loop 40912.168404 s，max() 40235.507032 s；max() 占总耗时约 97.9%。训练后外层监控状态仍需核实，监控样本仅覆盖前约 2 h 17 min，不把采样峰值当全程峰值。原始训练结果见 commit 1f22c469。无需重训或继续优化。

学习经验：区分 wall/CPU time、累计/独占 profile time、进程内存与进程树内存；通过实际操作数建模，不能只按原始文本规模外推；识别串行瓶颈后，更多 worker 未必有效。V2 训练只按第一个 special token 分隔，不能将单 delimiter 实验解释为完整多 special token API 验收。

## 3. 词表与编码实验

TinyStories 最长 token 15 bytes（如 b' accomplishment'）；OWT 64 bytes（重复 ÃÂ、重复连字符均有）。重复模式是否有语义并非 BPE 的选择标准。等 10K 词表排除 257 个基础及特殊 token 后，9743 个 learned tokens 中共有 4303（44.17%）；TS 偏人名和故事词汇，OWT 包含更多数字、符号、领域词汇和子词。OWT-10K 来自 OWT-32K 的有序前缀，不重训。

固定 seed 336、每个验证集 10 文档，60 个 round-trip 全部通过（commit 1331cb1）。bytes/token：

| tokenizer | TS | OWT |
|---|---:|---:|
| TS 10K | 4.146724 | 3.339651 |
| OWT 10K | 3.735244 | 3.968803 |
| OWT 32K | 4.084659 | 4.459196 |

各自适配的词表在相同输入中表现更好。等容量对照揭示语料差异，OWT 内部的 10K→32K 对照揭示容量的收益；不能仅凭不同语料的域内压缩率推断普遍规律。原先预测 TS 域内压缩率高于 OWT-32K 域内压缩率，实测相反；保留失败预测。实际压缩率是按 token 出现频率加权的长度，不是词表条目的平均长度。

Byte throughput = bytes/token × tokens/s。更短输出不代表编码更快：当前实现可能因更多 merge、候选搜索和内存访问而增加工作量。Hash Set membership 平均 O(1)，全局词表增大并不意味着线性扫描全部词表。具体耗时归因仍未 profile，不作确定性结论。

## 4. 剩余实验与下一章

小样本单进程 encode throughput：TS 501632.76 B/s，OWT 403720.82 B/s。按十进制 825 GB 估计单进程处理 Pile 分别约 19.0 和 23.7 天；OWT 速率是较相关的参考，但不代表 Pile 实测。四个完整语料合计约 14.46 GB，按各自抽样速率串行外推约 9 h 39 min，实际需用全量日志修订。

§2.7(d) 全量编码 harness commit 40556ae；用户已启动本地运行，尚未收到完成报告，未确认 smoke/full 状态。输出 data/tokenized 下四个 .npy 和 JSON 统计；不要提交大数组。验证 shape、dtype、ID range、EOT、实际吞吐率并保存 JSON。小样本 streaming vs encode 一致性检查不能替代全量语义正确性证明。raw→npy 转换需额外磁盘空间。此前 AI 生成了实验/序列化辅助脚本；严格正式课程 AI policy 禁止 AI 实现作业的任何部分，不应将其视为符合正式提交要求的独立实现。

理论复习结束后无需等待全部编码才阅读 §3.1。按官方 §3 顺序学习 Transformer LM 架构、batching/einsum、基础模块与 pre-norm block。核心实现由学习者完成，助教只解释、展示资料、核验实验、提供 API 说明和反馈，不再代写作业代码。不要新增职业规划、优化专项或复杂验收。
