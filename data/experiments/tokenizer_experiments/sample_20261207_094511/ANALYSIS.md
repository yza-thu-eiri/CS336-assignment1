# Tokenizer experiments — 2026-12-07

## Scope and evidence

CS336 §2.7(a,b), plus equal-capacity and reverse-domain controls. Raw results: commit 1331cb1c1dd9ace90834d6fac1c79ef765499e87; this directory's config.json, per_document.csv, summary.csv, results.json and status.json. Ten nonempty validation documents per corpus, seed 336, identical document hashes across the three tokenizers. EOT delimiters excluded. All 60 round-trip checks passed. OWT-10K is the prefix of OWT-32K, not a new training run.

## Prior vocabulary observations (learner's local console output)

Excluding 256 byte tokens and one special token: TS-10K and OWT-32K share 7,062 learned tokens; TS-10K and OWT-10K share 4,303 of 9,743 (44.165%). At equal capacity their average learned vocabulary entry lengths are 5.91645 and 5.65976 bytes respectively. TS favors story vocabulary and names; OWT includes more numerical, symbolic and domain-specific patterns. Vocabulary entry lengths are unweighted and are not actual encoding compression ratios.

## Observed encoding results

| Tokenizer | TS bytes/token | TS tokens | OWT bytes/token | OWT tokens |
|---|---:|---:|---:|---:|
| TS-10K | 4.146724 | 2106 | 3.339651 | 9866 |
| OWT-10K | 3.735244 | 2338 | 3.968803 | 8302 |
| OWT-32K | 4.084659 | 2138 | 4.459196 | 7389 |

TS sample: 8,733 bytes. OWT sample: 32,949 bytes. Aggregate compression = total bytes / total token count.

## Predictions versus evidence

- Own-corpus TS-10K > OWT-32K: contradicted on these samples (4.147 vs 4.459). This comparison changes both input corpus and tokenizer capacity.
- Equal capacity: supported. TS-10K produces 9.92% fewer tokens than OWT-10K on TS; OWT-10K produces 15.85% fewer tokens than TS-10K on OWT. Each wins on all ten respective documents.
- Larger OWT vocabulary: supported. OWT-32K produces 8.55% fewer tokens on TS and 11.00% fewer on OWT than OWT-10K, winning on every sampled document.
- Specialized smaller vocabulary vs general larger vocabulary: TS-10K produces 1.50% fewer tokens than OWT-32K on TS (4 wins, 6 ties, no losses), whereas OWT-32K produces 25.11% fewer tokens than TS-10K on OWT (10 wins). At equal capacity OWT-10K on TS retains 90.08% of TS-10K's compression ratio; TS-10K on OWT retains 84.15% of OWT-10K's. This is sample-specific asymmetric transfer, not evidence that general-domain tokenizers always transfer better.

## Reusable analysis lessons

1. Freeze predictions before measurement, including uncertain rankings; retain incorrect predictions.
2. Compare identical documents with paired measurements; separate training corpus from capacity using a nested vocabulary prefix without retraining. The training corpus sizes and distributions both differ, so do not claim to isolate diversity alone.
3. Report bytes/token and actual token counts, distinguishing ratio increases from token-count reductions. Use sum(bytes)/sum(tokens), not unweighted mean of document ratios or vocabulary-entry lengths.
4. Examine per-document wins/ties and not just aggregate means. Check lossless round trips before interpreting compression.
5. Preserve configuration, source/artifact hashes, sample indices and raw statistics; do not publish raw documents. Ten documents per corpus are sufficient for the requested exercise but do not establish population-level precision.
6. Current timings are exploratory (one sequential encode call per document, small samples); do not present as robust throughput benchmarks. Section 2.7(c,d) remain open. Qualitative segmentation examples were not saved; they may be inspected separately for (b) if needed.

This note records experimental evidence and analysis experience; it is not a substitute for the learner's own assignment responses.
