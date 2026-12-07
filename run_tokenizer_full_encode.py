"""Stream existing tokenizer output to a standard uint16 .npy file.

This is a data-serialization harness, not a tokenizer implementation.
Run a small --max-chars smoke test before processing complete datasets.
"""
import argparse
import hashlib
import itertools
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np

from cs336_basics.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = DATA / "experiments" / "bpe_v2"
ARTIFACTS = {
    "tinystories": BASE / "full_16workers_20261206_123525",
    "owt": BASE / "owt_32k_20261206_140806" / "artifacts",
}
FILES = {
    ("tinystories", "train"): DATA / "TinyStoriesV2-GPT4-train.txt",
    ("tinystories", "valid"): DATA / "TinyStoriesV2-GPT4-valid.txt",
    ("owt", "train"): DATA / "owt_train.txt",
    ("owt", "valid"): DATA / "owt_valid.txt",
}
EOT = "<|endoftext|>"
DTYPE = np.dtype("<u2")
BUFFER_TOKENS = 1_000_000


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=ARTIFACTS, required=True)
    p.add_argument("--split", choices=("train", "valid"), required=True)
    p.add_argument("--out-dir", type=Path, default=DATA / "tokenized")
    p.add_argument("--max-chars", type=int, default=None, help="smoke-test prefix only")
    p.add_argument("--chunk-chars", type=int, default=64 * 1024)
    args = p.parse_args()
    if args.chunk_chars <= 0 or (args.max_chars is not None and args.max_chars <= 0):
        p.error("chunk-chars and max-chars must be positive")
    source = FILES[args.dataset, args.split]
    artifact = ARTIFACTS[args.dataset]
    vocab_size = 10000 if args.dataset == "tinystories" else 32000
    with (artifact / "vocab.pkl").open("rb") as f:
        vocab = pickle.load(f)
    with (artifact / "merges.pkl").open("rb") as f:
        merges = pickle.load(f)
    assert set(vocab) == set(range(vocab_size))
    assert vocab[256] == EOT.encode()
    assert len(merges) == vocab_size - 257
    tokenizer = Tokenizer(vocab, merges, [EOT])

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.split}"
    if args.max_chars is not None:
        stem += f"_smoke_{args.max_chars}"
    final = out / f"{stem}.npy"
    raw = out / f"{stem}.bin.part"
    pending = out / f"{stem}.npy.part"
    report = out / f"{stem}.json"
    if any(x.exists() for x in (final, raw, pending, report)):
        raise FileExistsError(f"Existing output for {stem}; use another --out-dir or inspect existing files first")

    source_size = source.stat().st_size
    input_bytes = 0
    input_hash = hashlib.sha256()
    count = 0
    eot_count = 0
    max_id = -1

    def text_chunks(f):
        nonlocal input_bytes
        remaining = args.max_chars
        while remaining is None or remaining > 0:
            n = args.chunk_chars if remaining is None else min(remaining, args.chunk_chars)
            text = f.read(n)
            if not text:
                break
            encoded = text.encode("utf-8")
            input_bytes += len(encoded)
            input_hash.update(encoded)
            if remaining is not None:
                remaining -= len(text)
            yield text

    # One pass over input, keeping the original document delimiters and newlines.
    start = time.perf_counter()
    last_log = start
    with source.open("r", encoding="utf-8", newline="") as f, raw.open("xb") as dst:
        ids = iter(tokenizer.encode_iterable(text_chunks(f)))
        while True:
            batch = list(itertools.islice(ids, BUFFER_TOKENS))
            if not batch:
                break
            lo, hi = min(batch), max(batch)
            if lo < 0 or hi >= vocab_size:
                raise ValueError(f"Invalid token ID range: {lo}..{hi}")
            arr = np.asarray(batch, dtype=DTYPE)
            arr.tofile(dst)
            count += arr.size
            eot_count += int(np.count_nonzero(arr == 256))
            max_id = max(max_id, hi)
            now = time.perf_counter()
            if now - last_log >= 30:
                rate = input_bytes / (now - start)
                print(f"{stem}: read {input_bytes:,}/{source_size:,} bytes; "
                      f"{count:,} tokens; {rate / 1e6:.3f} MB/s", flush=True)
                last_log = now
        dst.flush()
        os.fsync(dst.fileno())
    encode_seconds = time.perf_counter() - start
    if args.max_chars is None and input_bytes != source_size:
        raise RuntimeError("Input byte count differs from source size")
    if count == 0 or raw.stat().st_size != count * DTYPE.itemsize:
        raise RuntimeError("Empty or inconsistent raw token file")

    # Now the length is known: create the .npy header and copy bounded slices.
    if shutil.disk_usage(out).free < raw.stat().st_size + 4096:
        raise OSError("Insufficient disk space for .npy conversion; raw .bin.part retained")
    convert_start = time.perf_counter()
    src = np.memmap(raw, mode="r", dtype=DTYPE, shape=(count,))
    dst = np.lib.format.open_memmap(pending, mode="w+", dtype=DTYPE, shape=(count,))
    for offset in range(0, count, BUFFER_TOKENS):
        end = min(offset + BUFFER_TOKENS, count)
        dst[offset:end] = src[offset:end]
    dst.flush()
    del dst
    check = np.load(pending, mmap_mode="r", allow_pickle=False)
    assert check.shape == (count,) and check.dtype == DTYPE
    for offset in range(0, count, BUFFER_TOKENS):
        end = min(offset + BUFFER_TOKENS, count)
        if not np.array_equal(check[offset:end], src[offset:end]):
            raise RuntimeError(f"Serialization mismatch at token {offset}")
    # For the smoke test, independently compare the streaming path to encode().
    if args.max_chars is not None:
        with source.open("r", encoding="utf-8", newline="") as f:
            expected = tokenizer.encode(f.read(args.max_chars))
        if not np.array_equal(check, np.asarray(expected, dtype=DTYPE)):
            raise RuntimeError("Smoke test: streaming encoding differs from encode()")
    del check, src
    pending.rename(final)
    raw.unlink()
    conversion_seconds = time.perf_counter() - convert_start

    stats = {
        "dataset": args.dataset,
        "split": args.split,
        "source": str(source),
        "source_file_bytes": source_size,
        "input_bytes": input_bytes,
        "input_sha256": input_hash.hexdigest(),
        "vocab_size": vocab_size,
        "vocab_sha256": file_hash(artifact / "vocab.pkl"),
        "merges_sha256": file_hash(artifact / "merges.pkl"),
        "tokenizer_source_sha256": file_hash(ROOT / "cs336_basics/tokenizer.py"),
        "dtype": DTYPE.str,
        "tokens": count,
        "eot_tokens": eot_count,
        "max_token_id": max_id,
        "bytes_per_token": input_bytes / count,
        "encode_and_write_seconds": encode_seconds,
        "input_bytes_per_second": input_bytes / encode_seconds,
        "npy_conversion_and_validation_seconds": conversion_seconds,
        "output_file": str(final),
        "output_file_bytes": final.stat().st_size,
        "serialization_check": "all tokens equal to raw buffer file",
        "stream_vs_encode_check": "passed" if args.max_chars is not None else "not performed on full dataset",
        "max_chars": args.max_chars,
        "chunk_chars": args.chunk_chars,
        "buffer_tokens": BUFFER_TOKENS,
        "state": "completed",
    }
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
