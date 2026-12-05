#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=".venv/bin/python"
ENTRY="train_bpe_experiment.py"
TRAIN="data/TinyStoriesV2-GPT4-train.txt"
VALID="data/TinyStoriesV2-GPT4-valid.txt"
VOCAB_SIZE=10000
OUT="data/experiments/bpe_v1"

mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

for FILE in "$PYTHON" "$ENTRY" "$TRAIN" "$VALID"; do
    if [[ ! -f "$FILE" ]]; then
        echo "Missing file: $FILE" >&2
        exit 1
    fi
done

# Virtual address space limit in KiB, not a physical RSS limit.
ulimit -v 28000000

echo "========== System Information =========="
date
nproc
free -h
"$PYTHON" --version
"$PYTHON" -c 'import regex; print("regex:", regex.__version__)'
ls -lh "$TRAIN" "$VALID"

echo "========== EXP-01: Official Tests =========="
"$PYTHON" -m pytest tests/test_train_bpe.py -v \
    2>&1 | tee "$OUT/tests.log"

echo "========== EXP-02: Small Dataset =========="
date
/usr/bin/time -v timeout -k 10s 10m \
    "$PYTHON" "$ENTRY" \
    "$VALID" "$VOCAB_SIZE" "$OUT/valid" \
    2>&1 | tee "$OUT/valid.log"

echo "========== EXP-03: CPU Profiling =========="
date
if /usr/bin/time -v timeout -k 10s 15m \
    "$PYTHON" -m cProfile \
    -o "$OUT/valid.prof" \
    "$ENTRY" "$VALID" "$VOCAB_SIZE" "$OUT/valid_profile" \
    2>&1 | tee "$OUT/profile.log"; then
    printf 'sort cumulative\nstats 30\nsort time\nstats 30\nquit\n' \
        | "$PYTHON" -m pstats "$OUT/valid.prof" \
        > "$OUT/profile_summary.txt"
else
    status=$?
    echo "Profiling failed or timed out (exit $status)." >&2
    exit "$status"
fi

echo "========== EXP-04: Full TinyStories =========="
date
/usr/bin/time -v timeout -k 10s 30m \
    "$PYTHON" "$ENTRY" \
    "$TRAIN" "$VOCAB_SIZE" "$OUT/train" \
    2>&1 | tee "$OUT/train.log"

echo "========== Experiments Finished Successfully =========="
date
