"""Compare three existing tokenizers on identical validation-document samples.

Supplementary experiment harness only: imports the learner's Tokenizer unchanged.
No training, no full-corpus encoding, no raw documents or pickle outputs.
"""
import argparse
import csv
import hashlib
import json
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer

EOT = b"<|endoftext|>"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = DATA / "experiments" / "bpe_v2"
CORPORA = {
    "TinyStories": DATA / "TinyStoriesV2-GPT4-valid.txt",
    "OpenWebText": DATA / "owt_valid.txt",
}
ARTIFACTS = {
    "TinyStories": BASE / "full_16workers_20261206_123525",
    "OpenWebText": BASE / "owt_32k_20261206_140806" / "artifacts",
}
HYPOTHESES = {
    "own_corpus": "TinyStories-10K on TinyStories may exceed OpenWebText-32K on OpenWebText.",
    "cross_domain": "OpenWebText-32K may retain more of the in-domain compression advantage on TinyStories than the reverse.",
    "equal_capacity": "TinyStories-10K may outperform OpenWebText-10K on TinyStories; the reverse on OpenWebText.",
    "rank": {
        "TinyStories": ["TinyStories-10K", "OpenWebText-32K", "OpenWebText-10K"],
        "OpenWebText": ["OpenWebText-32K", "OpenWebText-10K", "TinyStories-10K"],
    },
    "note": "Pre-experiment hypotheses, not results; TinyStories-10K versus OpenWebText-32K on TinyStories is particularly uncertain.",
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample_documents(path, count, seed):
    # Uniform reservoir sampling over nonempty delimiter-separated documents.
    # Preserve all original document bytes except the delimiter itself.
    # Binary line iteration is safe here because EOT contains no newline.
    rng = random.Random(seed)
    reservoir = []
    pending = bytearray()
    seen = 0
    digest = hashlib.sha256()

    def consider(raw):
        nonlocal seen
        if not raw.strip():
            return
        seen += 1
        if seen <= count:
            reservoir.append((seen, bytes(raw)))
        else:
            j = rng.randrange(seen)
            if j < count:
                reservoir[j] = (seen, bytes(raw))

    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            parts = line.split(EOT)
            pending.extend(parts[0])
            for part in parts[1:]:
                consider(pending)
                pending = bytearray(part)
        consider(pending)

    if seen < count:
        raise ValueError(f"{path}: only {seen} nonempty documents")
    return sorted(reservoir), seen, digest.hexdigest()


def load_artifacts(path, size):
    # Only load locally generated, trusted pickle files.
    with (path / "vocab.pkl").open("rb") as f:
        vocab = pickle.load(f)
    with (path / "merges.pkl").open("rb") as f:
        merges = pickle.load(f)
    assert set(vocab) == set(range(size))
    assert len(merges) == size - 257
    assert all(vocab[i] == bytes([i]) for i in range(256))
    assert vocab[256] == EOT
    assert all(vocab[i + 257] == a + b for i, (a, b) in enumerate(merges))
    return vocab, merges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=336)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    status = out / "status.json"
    status.write_text(json.dumps({"state": "running"}) + "\n")
    try:
        tv, tm = load_artifacts(ARTIFACTS["TinyStories"], 10000)
        ov, om = load_artifacts(ARTIFACTS["OpenWebText"], 32000)
        specs = [
            ("TinyStories-10K", tv, tm),
            ("OpenWebText-10K", {i: ov[i] for i in range(10000)}, om[:9743]),
            ("OpenWebText-32K", ov, om),
        ]
        sample_sets = {}
        sample_meta = {}
        for corpus, path in CORPORA.items():
            docs, seen, digest = sample_documents(path, 10, args.seed)
            sample_sets[corpus] = [
                (index, raw.decode("utf-8"), len(raw), hashlib.sha256(raw).hexdigest())
                for index, raw in docs
            ]
            sample_meta[corpus] = {
                "path": str(path.relative_to(ROOT)),
                "file_bytes": path.stat().st_size,
                "file_sha256": digest,
                "nonempty_document_count": seen,
                "documents": [
                    {"document_index": i, "bytes": n, "sha256": h}
                    for i, _, n, h in sample_sets[corpus]
                ],
            }

        config = {
            "assignment": "CS336 Spring 2026 section 2.7(a,b), supplementary controls",
            "seed": args.seed,
            "sample_size_per_corpus": 10,
            "sampling": "uniform reservoir over nonempty validation documents; EOT excluded, remaining bytes preserved",
            "document_index": "1-based among nonempty documents",
            "ratio": "sum UTF-8 bytes / sum encoded token IDs",
            "timing": "single sequential encode call per document; excludes sampling, loading, decode checks and serialization; exploratory only",
            "python": sys.version,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "tokenizer_source_sha256": sha256(ROOT / "cs336_basics/tokenizer.py"),
            "script_sha256": sha256(Path(__file__).resolve()),
            "corpora": sample_meta,
            "artifacts": {
                name: {
                    "directory": str(path.relative_to(ROOT)),
                    "vocab_sha256": sha256(path / "vocab.pkl"),
                    "merges_sha256": sha256(path / "merges.pkl"),
                }
                for name, path in ARTIFACTS.items()
            },
            "owt_10k": "first 10000 vocab IDs and first 9743 merges, no retraining",
            "hypotheses": HYPOTHESES,
        }
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        rows = []
        summary = []
        for name, vocab, merges in specs:
            tok = Tokenizer(dict(vocab), list(merges), [EOT.decode("ascii")])
            tok.encode("Warm-up: a short sentence.")
            for corpus, docs in sample_sets.items():
                group = []
                for index, text, nbytes, digest in docs:
                    start = time.perf_counter_ns()
                    ids = tok.encode(text)
                    elapsed = (time.perf_counter_ns() - start) / 1e9
                    assert ids and all(0 <= i < len(vocab) for i in ids)
                    assert tok.decode(ids) == text, (name, corpus, index)
                    group.append({
                        "tokenizer": name, "corpus": corpus, "document_index": index,
                        "document_sha256": digest, "bytes": nbytes, "tokens": len(ids),
                        "bytes_per_token": nbytes / len(ids), "encode_seconds": elapsed,
                    })
                rows.extend(group)
                nbytes = sum(r["bytes"] for r in group)
                ntokens = sum(r["tokens"] for r in group)
                seconds = sum(r["encode_seconds"] for r in group)
                result = {
                    "tokenizer": name, "corpus": corpus, "documents": len(group),
                    "bytes": nbytes, "tokens": ntokens,
                    "bytes_per_token": nbytes / ntokens, "encode_seconds": seconds,
                    "bytes_per_second": nbytes / seconds,
                }
                summary.append(result)
                print(f"{name:18s} {corpus:12s} {nbytes:10,d} bytes  "
                      f"{ntokens:9,d} tokens  {nbytes / ntokens:.6f} bytes/token  "
                      f"{seconds:.4f}s", flush=True)

        for filename, records in [("per_document.csv", rows), ("summary.csv", summary)]:
            with (out / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)

        ratios = {(r["tokenizer"], r["corpus"]): r["bytes_per_token"] for r in summary}
        comparisons = {
            "TinyStories_equal_capacity_ratio": ratios["OpenWebText-10K", "TinyStories"] / ratios["TinyStories-10K", "TinyStories"],
            "OpenWebText_equal_capacity_ratio": ratios["TinyStories-10K", "OpenWebText"] / ratios["OpenWebText-10K", "OpenWebText"],
            "TinyStories_owt_32k_vs_10k": ratios["OpenWebText-32K", "TinyStories"] / ratios["OpenWebText-10K", "TinyStories"],
            "OpenWebText_owt_32k_vs_10k": ratios["OpenWebText-32K", "OpenWebText"] / ratios["OpenWebText-10K", "OpenWebText"],
            "TinyStories_owt32k_vs_tiny10k": ratios["OpenWebText-32K", "TinyStories"] / ratios["TinyStories-10K", "TinyStories"],
            "OpenWebText_tiny10k_vs_owt32k": ratios["TinyStories-10K", "OpenWebText"] / ratios["OpenWebText-32K", "OpenWebText"],
        }
        (out / "results.json").write_text(json.dumps({
            "summary": summary, "ratios": comparisons,
            "roundtrip_checks_passed": len(rows),
            "note": "10 documents per corpus; not a corpus-wide or statistically precise estimate.",
        }, indent=2) + "\n")
        status.write_text(json.dumps({"state": "completed"}) + "\n")
        print(f"Saved: {out}", flush=True)
    except BaseException as exc:
        status.write_text(json.dumps({"state": "failed", "error": repr(exc)}) + "\n")
        raise


if __name__ == "__main__":
    main()
