#!/usr/bin/env bash
# Experiment orchestration only. Does not edit the user's tokenizer.
set -euo pipefail
export LC_ALL=C PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
cd "$(git rev-parse --show-toplevel)"
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
VALID="$ROOT/data/TinyStoriesV2-GPT4-valid.txt"
TRAIN="$ROOT/data/TinyStoriesV2-GPT4-train.txt"
BASE=241b4d635585599488fd1a03424c5bc0004918e6
RUN="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/data/experiments/bpe_v1_1/$RUN"
REPORT="$OUT/report"
ART="$OUT/artifacts"
REF=refs/heads/bpe-experiment-results
for f in "$PY" "$VALID" "$TRAIN" train_bpe_experiment.py cs336_basics/tokenizer.py; do
  test -f "$f" || { echo "Missing: $f"; exit 1; }
done
git fetch origin main
git cat-file -e "$BASE"
test "$(git hash-object cs336_basics/tokenizer.py)" != "$BASE" || {
  echo "Current tokenizer is identical to V1. Save your V1.1 changes first."; exit 1;
}
mkdir -p "$REPORT" "$ART"
TMP="$(mktemp -d)"
cleanup() {
  if test -d "$TMP/publish"; then
    git -C "$ROOT" worktree remove --force "$TMP/publish" || true
  fi
  rm -rf -- "$TMP"
}
trap cleanup EXIT
# Isolated snapshots; current working tree and staging area remain untouched.
for v in v1 v1_1; do
  mkdir -p "$TMP/$v"
  cp -a cs336_basics tests train_bpe_experiment.py pyproject.toml "$TMP/$v/"
  if test -f uv.lock; then cp uv.lock "$TMP/$v/"; fi
  find "$TMP/$v" -type d -name __pycache__ -prune -exec rm -rf {} +
done
git cat-file blob "$BASE" > "$TMP/v1/cs336_basics/tokenizer.py"
test "$(git hash-object "$TMP/v1/cs336_basics/tokenizer.py")" = "$BASE"
{
  date -Is
  printf 'HEAD: '; git rev-parse HEAD
  printf 'V1 tokenizer blob: %s\n' "$BASE"
  printf 'V1.1 tokenizer blob: '; git hash-object "$TMP/v1_1/cs336_basics/tokenizer.py"
  printf 'Harness blob: '; git hash-object train_bpe_experiment.py
  printf 'CPU power configuration: user reports AC max processor state 99%%; verify externally.\n'
  "$PY" -VV
  "$PY" -c 'import regex; print("regex:", regex.__version__)'
  nproc
  free -h
  stat -c '%n %s bytes' "$VALID" "$TRAIN"
  sha256sum "$VALID"
} > "$REPORT/environment.txt"
# Preserve existing full-scale evidence without re-running the 2.1 GB corpus.
mkdir -p "$REPORT/historical_v1"
for f in tests.log valid.log profile.log profile_summary.txt train_cpu99.log train_cpu99_profile.log train_profile_summary.txt; do
  if test -f "$ROOT/data/experiments/bpe_v1/$f"; then
    cp "$ROOT/data/experiments/bpe_v1/$f" "$REPORT/historical_v1/$f.txt"
  fi
done
for v in v1 v1_1; do
  echo "========== Official tests: $v =========="
  (
    cd "$TMP/$v"
    export PYTHONPATH="$TMP/$v"
    "$PY" -c 'from pathlib import Path; import cs336_basics.tokenizer as t; assert Path(t.__file__).resolve() == Path("cs336_basics/tokenizer.py").resolve(), t.__file__'
    "$PY" -m pytest tests/test_train_bpe.py -v
  ) 2>&1 | tee "$REPORT/$v-tests.txt"
done
bench() {
  local v="$1" tag="$2" kind="$3"
  local dest="$ART/$v-$tag"
  mkdir -p "$dest"
  echo "========== $v / $tag =========="
  (
    cd "$TMP/$v"
    export PYTHONPATH="$TMP/$v"
    if test "$kind" = profile; then
      /usr/bin/time -f '%e\t%U\t%S\t%M\t%x' -o "$REPORT/$v-$tag.time.tsv" \
        timeout -k 10s 15m "$PY" -m cProfile -o "$dest/run.prof" \
        train_bpe_experiment.py "$VALID" 10000 "$dest"
    else
      /usr/bin/time -f '%e\t%U\t%S\t%M\t%x' -o "$REPORT/$v-$tag.time.tsv" \
        timeout -k 10s 10m "$PY" train_bpe_experiment.py "$VALID" 10000 "$dest"
    fi
  ) 2>&1 | tee "$REPORT/$v-$tag.txt"
}
# One warm-up per version, then balanced interleaved measurements.
bench v1 warmup plain
bench v1_1 warmup plain
for i in 1 2 3; do
  if test "$i" = 2; then
    bench v1_1 "run$i" plain
    bench v1 "run$i" plain
  else
    bench v1 "run$i" plain
    bench v1_1 "run$i" plain
  fi
done
bench v1 profile profile
bench v1_1 profile profile
# Compare decoded Python values, not just pickle byte ordering.
# Only load locally generated artifacts.
"$PY" - "$OUT" "$ROOT" <<'PY'
import csv, hashlib, json, pickle, pstats, statistics, sys
from pathlib import Path

out, root = map(Path, sys.argv[1:])
report = out / "report"
art = out / "artifacts"

def read_pair(folder):
    return tuple(pickle.loads((folder / f).read_bytes()) for f in ("vocab.pkl", "merges.pkl"))

reference = read_pair(art / "v1-run1")
checks = {}
for folder in sorted(art.iterdir()):
    same = read_pair(folder) == reference
    checks[folder.name] = {"semantic_equal_to_v1": same,
        "vocab_sha256": hashlib.sha256((folder / "vocab.pkl").read_bytes()).hexdigest(),
        "merges_sha256": hashlib.sha256((folder / "merges.pkl").read_bytes()).hexdigest()}
hist = root / "data/experiments/bpe_v1"
full_check = None
if all((hist / name / f).is_file() for name in ("train_cpu99", "train_cpu99_profile") for f in ("vocab.pkl", "merges.pkl")):
    full_check = read_pair(hist / "train_cpu99") == read_pair(hist / "train_cpu99_profile")
(report / "correctness.json").write_text(json.dumps({"valid": checks, "historical_full_pair_equal": full_check}, indent=2))
rows = []
for v in ("v1", "v1_1"):
    for tag in ("warmup", "run1", "run2", "run3", "profile"):
        values = (report / f"{v}-{tag}.time.tsv").read_text().strip().split("\t")
        rows.append([v, tag, *values])
with (report / "timings.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["version", "run", "wall_s", "user_s", "system_s", "max_rss_kib", "exit_status"])
    w.writerows(rows)
summary = {}
for v in ("v1", "v1_1"):
    times = [float(r[2]) for r in rows if r[0] == v and r[1].startswith("run")]
    summary[v] = {"wall_samples_s": times, "median_wall_s": statistics.median(times)}
    stat = pstats.Stats(str(art / f"{v}-profile" / "run.prof"))
    with (report / f"{v}-profile-summary.txt").open("w") as f:
        stat.stream = f
        stat.sort_stats("cumulative").print_stats(40)
        stat.sort_stats("time").print_stats(40)
    with (report / f"{v}-profile-functions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["file", "line", "function", "primitive_calls", "total_calls", "self_s", "cumulative_s"])
        for (file, line, name), (cc, nc, tt, ct, callers) in sorted(stat.stats.items()):
            w.writerow([file, line, name, cc, nc, tt, ct])
    summary[v]["profile_total_s"] = stat.total_tt
    summary[v]["profile_calls"] = stat.total_calls
summary["valid_wall_saved_s"] = summary["v1"]["median_wall_s"] - summary["v1_1"]["median_wall_s"]
summary["valid_speedup"] = summary["v1"]["median_wall_s"] / summary["v1_1"]["median_wall_s"]
summary["all_valid_outputs_equal"] = all(x["semantic_equal_to_v1"] for x in checks.values())
(report / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if not summary["all_valid_outputs_equal"]:
    print("WARNING: candidate output differs; do not interpret performance as equivalent work.")
PY
# Push ONLY selected textual evidence to a dedicated branch in the same repo.
# No data corpora, pickles, .prof files, current solution edits, or staged files.
if git ls-remote --exit-code --heads origin "$REF" >/dev/null; then
  git fetch origin "$REF"
  PARENT="$(git rev-parse FETCH_HEAD)"
else
  rc=$?
  test "$rc" = 2 || exit "$rc"
  PARENT="$(git rev-parse origin/main)"
fi
git worktree add --detach "$TMP/publish" "$PARENT"
REL="data/experiments/bpe_v1_1/$RUN/report"
mkdir -p "$TMP/publish/$REL"
# Copy only the explicitly supported textual extensions from the report folder.
while IFS= read -r -d '' file; do
  rel="$(realpath --relative-to="$REPORT" "$file")"
  mkdir -p "$(dirname "$TMP/publish/$REL/$rel")"
  cp "$file" "$TMP/publish/$REL/$rel"
done < <(find "$REPORT" -type f \( -name '*.txt' -o -name '*.json' -o -name '*.csv' -o -name '*.tsv' \) -print0)
git -C "$TMP/publish" add -f -- "$REL"
git -C "$TMP/publish" commit -m "BPE V1 vs V1.1 downscale benchmark $RUN"
git -C "$TMP/publish" push origin "HEAD:$REF"
echo "SUCCESS: $REL"
echo "Results branch: bpe-experiment-results"
echo "Local raw artifacts: $ART"
echo "Result commit: $(git -C "$TMP/publish" rev-parse HEAD)"
