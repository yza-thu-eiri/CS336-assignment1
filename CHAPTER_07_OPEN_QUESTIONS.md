# Chapter 7 — 待验证问题表

更新时间：2026-12-09。仅记录疑问、已知证据和待验证方向，不是作业答案或新增训练计划。按官方题序继续学习；全部问题先积累，再统一决定是否值得补实验。

数据根目录：[overnight v4](data/experiments/lm/overnight_ch7_20261208_v4/)，[S01 LR sweep](data/experiments/lm/s01_lr_sweep_20261208_221414/)。
状态：Open = 未解决；Partial = 已有部分证据；Closed = 经证据验证解决。尚未运行的实验不得当作已完成。

| ID | 问题 | 已有证据 | 仍需区分 / 最小验证方向 | 状态 |
|---|---|---|---|---|
| LR-01 | 最优 LR 是否接近稳定性边界？ | 短程 1000 steps 最低 val loss 为 LR=0.002 (2.06851)；完整 40000 steps 中 0.001/0.002/0.003 的 val loss 分别为 1.37439/1.35983/1.35770；0.01 短程 2.78443；0.3、1 出现明显 spike，稳定性扫描均完成。 | 定义短暂 spike、持续不稳定、非有限值三类指标；检查 0.003–0.01 的局部区间；不要把正常退出等同稳定，也不要把 spike 等同持续发散。 | Open |
| LR-02 | 短程粗搜能否代表长程最优 LR？ | 0.001/0.003 短程 2.16566/2.16883，长程 1.37439/1.35770；短程和长程 warmup 与 decay 的绝对长度不同。 | 比较相同 schedule 前缀和不同预算下排名；注意单 seed 的微小差别。 | Open |
| LR-03 | LR=1 的恢复是否必须依赖 cosine decay？ | Max LR=1，step 200 val loss 199.94，step 1000 为 4.57；实际 LR 从约 0.973 降到 0.1。 | 保持其他配置与 warmup 不变，比较原 schedule 与 warmup 后恒定 LR；结果未知。 | Open |
| LR-04 | 在 LR 仍增加时为什么能够从 spike 恢复？ | Max LR=0.3，step 10 train loss 19.089、actual LR 0.027；step 40 train loss 5.546、actual LR 0.117。恢复发生在 decay 前。 | 记录逐步 train loss、裁剪前梯度范数、更新范数；区分 AdamW 状态、clipping、归一化等机制；不能由此推广到 LR=1。 | Partial |
| LR-05 | 是否是 warmup、clipping、AdamW 或 RMSNorm 掩盖了不稳定性？ | 当前训练统一使用 warmup、cosine decay、global grad clipping=1、AdamW；缺少裁剪前梯度和更新范数。 | 优先增加观测量，再按单变量控制做必要的消融；不预设哪种机制起主导作用。 | Open |
| LR-06 | 最优 LR 附近的 spike 是否被日志采样漏掉？ | S01 每 10 steps 记录 train loss，stability 每 5 steps，val 每 100 steps；未记录 grad norm。 | 在少量候选短程运行中提高采样频率，检查监控开销及异常判定。 | Open |
| BS-01 | Batch 越大 evaluation 耗时是否越长？ | v4 固定每次 evaluation 为 262144 tokens；短程 B=1/8/16/32/64/128 的 eval duration 中位附近采样值为 5.553/1.386/1.296/1.254/1.221/1.206 秒（取排序后中间索引）。 | 区分单个 eval batch、一次完整 evaluation、总 evaluation 时间；另核对上午讨论的具体实验组及是否固定 eval_batches。 | Partial |
| BS-02 | Batch 与 LR 应如何共同选择？ | 固定 8.192M tokens 短程实验及部分 batch 的 LR sweep 已有；完整 B=16/32/64/128 的 Max LR 分别为 .0015/.003/.003/.003。 | 区分固定 LR 的 batch 效应与各 batch 调参后的整体表现；比较等 tokens、等 wall time、等 steps 的不同问题。 | Open |
| BS-03 | full batch 对照中哪些变化属于混杂变量？ | B=16/32/64/128，steps=80000/40000/20000/10000，eval_batches=64/32/16/8，eval_interval=2000/1000/500/250；均 327.68M train tokens、262144 eval tokens/次。B16 LR 不同。 | 记录固定量与由 batch 派生的量；B16 与其他组的 LR 差异无法归因给 batch 本身；固定 LR 对照的实际完成状态需核对。 | Partial |
| BS-04 | 为什么完整训练中 B=128 后期超过 B=32/64，而短程排名不同？ | 固定 LR=.003，短程 B32/64/128 final loss 2.14468/2.11580/2.28872；完整训练 1.35770/1.33245/1.32801。长程内部也有曲线交叉。 | 区分更新次数、梯度噪声、AdamW 状态、训练预算与 schedule 的影响；同前缀比较和多 seed。 | Open |
| BS-05 | 硬件吞吐饱和点与优化意义上的 critical batch size 分别在哪里？ | 短程 B32/64/128 吞吐 56207/58174/59360 tokens/s，峰值显存 4679/9073/17869 MiB；未测到显存上限。 | 区分硬件与优化两个概念；必要时 profiling 与更大 batch 的短程边界检查。 | Open |
| GEN-01 | 文本生成交付是否完成？ | ts_full_lr_1e-3 和 ts_full_lr_3e-3 的 generation_status.txt 均为 SKIP: matching tokenizer pickle files missing。 | 确认原 checkpoint 和匹配 tokenizer 可用后补生成；不凭空构造输出，不需要默认重训。 | Open |
| NORM-01 | 去掉 RMSNorm 后的训练稳定性边界在哪里？ | nonorm Max LR=.003 在 step 2400 train loss=42966.90625、2800=NaN 后终止，最后有效 val loss=2.35184 at step 2000；Max LR=.0003 完整训练 val loss=1.47415。 | 已证实高 LR 组数值发散，但未确定最优/临界 LR；比较 activation/gradient/update norm 时区分实际 LR 和 Max LR。 | Partial |

## 外部旁证（2026-12-09）

- [官方 Discussions](https://github.com/stanford-cs336/assignment1-basics/discussions)、[Issues](https://github.com/stanford-cs336/assignment1-basics/issues)：当前公开检索未定位直接讨论；[官方课程](https://cs336.stanford.edu/) 的 Slack/助教讨论未能访问。
- [XLOverflow 学习记录](https://xloverflow.github.io/2026/02/09/CS336/CS336-Assignment-1-Building-a-Transformer-Language-Model-from-Scratch/index.html)：搜索摘要报告类似高 LR 未出现预期不稳定；作者对 warmup、decay、clipping、RMSNorm 的解释只是其归因，全文和原始曲线尚未核验。
- [Google Tuning Playbook FAQ](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/faq)：作为概念参考，区分最优 LR 是否受稳定性限制。
- [Edge of Stability](https://arxiv.org/abs/2103.00065)、[Adaptive Edge of Stability](https://arxiv.org/abs/2207.14484)：理论参考，不等同于本作业的经验性 LR sweep。

后续只追加实际遇到的问题；对照实验的设计和运行结果另记，并回填证据与状态。