# Assignment 1 — BPE Training closeout and handoff

Date: 2026-12-06. Active teaching reference: Stanford CS336 Spring 2026 Assignment 1 (Basics), handout v26.0.3, §2.4–2.7. The repository README retains its historical Spring 2025 label; do not use that label to change the selected handout. The official assignment remains the sole learning sequence.

## Status

The learner has independently implemented byte-level BPE training. The TinyStories full-corpus performance work is complete. Do not start another optimization project. OpenWebText training and short interpretation are outstanding; encoding/decoding can begin independently while they run.

| Item | Evidence / state |
|---|---|
| train_bpe (15 points) | V1 and four-worker V2 passed all three provided tests (V2 result reported by learner). |
| TinyStories 10K | Full corpus trained successfully in V1, V2-4, V2-16; vocab and ordered merges serialized locally. |
| TinyStories profiling | Completed, both cProfile and phase/worker timing. |
| Final V2-16 regression/equivalence | Not yet evidenced in a committed report; compare local pickles and rerun official tests before declaring full regression pass. |
| OpenWebText 32K (2 points) | Download and single-run instrumentation prepared; actual full result pending. |
| §2.6 tokenizer (15 points) | Next independent learning task. |
| §2.7 tokenizer_experiments (4 points) | After implementing the tokenizer; requires both trained vocabularies and corpora. |

V2 currently uses special_tokens[0] for chunking and removing special tokens. The experiments use one delimiter, <|endoftext|>. Passing the supplied tests is not proof of correct empty/multiple-special-token behavior. Do not silently claim universal compliance. Resolve the full training API requirement if necessary, without expanding into unrelated optimization.

## Frozen evidence

Dataset: TinyStories Train 2,227,753,162 bytes, Valid 22,502,601 bytes. Vocabulary 10,000, 9,743 merges. Latest measured full-run results:

| Implementation | Python Training Time (s) | GNU wall (s) | GNU user + system CPU (s) |
|---|---:|---:|---:|
| V1 serial | 179.039 | 164.73 | 165.35 |
| V2 four workers | 142.553 | 133.73 | 297.31 |
| V2 sixteen workers | 95.120 | 87.72 | 380.57 |

Use one clock consistently when comparing. The discrepancies between GNU and Python elapsed times remain unresolved. Sixteen-worker measurement is one run, without detailed phase instrumentation; four-worker measurement includes low-overhead diagnostics. This is not a controlled repeated benchmark. V1.1 was measured on Valid, not on a separate full-corpus run. Full V2-16 longest token: b' accomplishment', 15 bytes. Matching longest token and sizes alone does not establish identical vocab/merges.

- V1 historical report: [bpe-experiment-results](https://github.com/yza-thu-eiri/CS336-assignment1/tree/bpe-experiment-results/data/experiments/bpe_v1_1/20261205T130902Z/report)
- V2 Valid normal and cProfile: commit 888e72a, data/experiments/bpe_v2/
- V2 Valid phase diagnostics: commit 7c608d1, diagnostics_20261206_122151/
- V2 four-worker full: commit 32c59fa, full_20261206_122938/
- V2 sixteen-worker full: commit 979414f, full_16workers_20261206_123525.log
- Current sixteen-worker tokenizer blob: 7e532208f75622328fff65020294a88722816469.

Four-worker full phase results: starmap 68.090960 s; merge 74.050264 s; parent CPU 68.578824 s; worker CPU sum 228.358680 s; worker wall sum 271.918611 s, worker execution span 68.039976 s. Global pre-token types 59,933, initial pair types 2,108. On Valid: merge 12.263775 s, 13,111 pre-token types, 932 initial pair types. Corpus growth ~99x; historical lambda call growth 3.70x; observed merge time growth 6.04x. The first full prediction (110 s central) underestimated serial merge costs; the subsequent ideal 16-worker extrapolation (91.46 s) was close to measured 95.12 s but does not establish per-phase scaling.

V1 historical cProfile: regex.findall cumulative 112.982 s; builtins.max cumulative 63.373 s; dict.keys self 33.933 s; total 300.348 s. Cumulative times overlap; cProfile is intrusive. V2 cProfile does not cover child computation adequately. Four-worker full per-process RSS peaks sum to about 4.43 GiB, not a simultaneous tree measurement. V2-16 parent peak 0.117 GiB, GNU max RSS 296,772 KiB, neither is total tree memory. Do not conflate these measurements.

## Pending OWT closeout — no extra experiment

Download: `bash download_owt.sh`. Re-run to resume; default four network connections; OWT_CONNECTIONS=2 if unstable. Keep the verified archives, decoded files and manifests locally. Training: `.venv/bin/python -u run_owt_bpe.py`. This orchestrates checks, a tiny smoke test and one actual OWT 32K run. See scripts for exact behavior. The download and training scripts were committed in c3ef3e9 and a7f729b; WSL end-to-end execution has not yet been reported. No claim that the job is already running or completed.

The runner pins the 16-worker source blob, checks dataset manifests and hashes, records phase/worker timing, process-tree RSS/PSS samples, merge progress/counters, max() timing, and serializes vocab/merges. It does not implement a checkpoint/restart mechanism for BPE training itself. Memory guard is best-effort, not a strict isolation limit. If training fails, inspect retained status/log/events before considering a rerun. Do not automatically launch additional full runs.

After user pushes results, read the actual latest commit and result directory. Check status.json, TinyStories equivalence report, train.log, memory_summary.json, phase/worker/event CSVs under artifacts/, merge_counters.json, vocab_comparison.json, and official test log if available. Record actual longest OWT token, runtime, memory, and a brief comparison with TinyStories. Answer handout train_bpe_tinystories (a,b) and train_bpe_expts_owt (a,b) in the requested one-to-two sentences per subquestion, distinguishing measured results from interpretation. Do not invent OWT results. Verify final 16-worker tests separately if still missing. Preserve all local pickle artifacts for §2.6–2.7; do not commit raw corpora, compressed archives or pickles.

## Learning conclusions to retain

- Corpus partition uses binary byte offsets, boundaries at the start of the document delimiter; literal bytes.split is distinct from regex splitting, and UTF-8 encode/decode is distinct from regex.escape.
- Pool.starmap unpacks argument tuples, waits for results and preserves task order; workers return local pre-token frequency maps, and main reduces counts before constructing the PTT.
- Only pre-tokenization is parallelized. The globally ordered BPE merge loop remains serial. More workers reduce latency without necessarily reducing aggregate CPU consumption.
- Cross-process monotonic timestamps show overlap and balance. Sum of task wall times divided by execution span measures average concurrent tasks; sum of CPU times divided by span measures average active CPU-core equivalents. Pool/IPC timing boundaries are approximate, not isolated pure overhead.
- Measure stage boundaries instead of placing heavyweight instrumentation inside hot loops. Distinguish wall time, process CPU time, cumulative vs exclusive profile time, per-process RSS and sampled process-tree memory. Model scaling by operation counts and stage behavior rather than corpus bytes alone.
- Student understands the design and does not want further profiling or optimization lessons here.

## New-window handoff prompt

Continue Stanford CS336 Spring 2026 Assignment 1 (Basics) in the CS336 project. Repo: yza-thu-eiri/CS336-assignment1, main. Read BPE_TRAINING_HANDOFF.md and the latest relevant STUDY_HANDBOOK.md in yza-thu-eiri/CS336-Language-Modeling-from-Scratch. Use the exact Spring 2026 handout v26.0.3 attached to this project; reopen it and start at §2.6 BPE Tokenizer: Encoding and Decoding (PDF p.10 onward). Do not re-teach §2.4–2.5 or redesign BPE training. OWT 32K is pending; the current window will handle its result closeout; do not block learning §2.6 on that result. Begin by reading/explaining the official material in order, including §2.6.1 and following subsections, then the official tokenizer task. Student writes the core algorithm. Explain concrete API inputs/outputs and minimal examples only when needed; do not generate assignment solutions. Follow AGENTS.md. Do not jump straight to implementation or §2.7; move forward when the learner requests it. For future supplementary scripts (not assignment solutions), deliver via GitHub commit with pull/run/push commands, not manual file copying. Use actual logs and source evidence for claims. Keep the learning process simple and avoid career planning or extra optimization tasks.
