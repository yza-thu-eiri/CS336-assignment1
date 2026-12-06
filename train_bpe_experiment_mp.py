"""Experiment harness for the existing BPE trainer."""

import argparse
import pickle
import resource
import time
from pathlib import Path

from cs336_basics.tokenizer_mp import train_bpe_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("vocab_size", type=int)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    special_tokens = ["<|endoftext|>"]
    print(f"Input path: {args.input_path}", flush=True)
    print(f"Target vocab size: {args.vocab_size}", flush=True)
    print(f"Special tokens: {special_tokens}", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)

    start = time.perf_counter()
    vocab, merges = train_bpe_tokenizer(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=special_tokens,
    )
    elapsed = time.perf_counter() - start

    # Linux reports ru_maxrss in KiB (this harness targets WSL/Linux).
    peak_memory_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    with (args.output_dir / "vocab.pkl").open("wb") as f:
        pickle.dump(vocab, f)
    with (args.output_dir / "merges.pkl").open("wb") as f:
        pickle.dump(merges, f)

    longest_token = max(vocab.values(), key=len)
    print(f"Training time: {elapsed:.3f} s")
    print(f"Peak RSS: {peak_memory_gib:.3f} GiB")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Merge count: {len(merges)}")
    print(f"Longest token: {longest_token!r}")
    print(f"Longest token length: {len(longest_token)} bytes")
    print(f"Saved vocabulary: {args.output_dir / 'vocab.pkl'}")
    print(f"Saved merges: {args.output_dir / 'merges.pkl'}")


if __name__ == "__main__":
    main()
