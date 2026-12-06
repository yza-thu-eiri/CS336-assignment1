#!/usr/bin/env bash
# Fetch the exact Stanford CS336 OWT sample; no Python packages or HF login needed.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
cd data
export LC_ALL=C
REV=488afadefc224407de5645a3c8c53b64ed923537
BASE="${HF_ENDPOINT:-https://huggingface.co}"
BASE="${BASE%/}"
CONNECTIONS="${OWT_CONNECTIONS:-4}"
[[ "$CONNECTIONS" =~ ^([1-9]|1[0-6])$ ]] || { echo "OWT_CONNECTIONS must be 1..16" >&2; exit 1; }
exec 9>.owt_download.lock
flock -n 9 || { echo "Another OWT download is running." >&2; exit 1; }

download_one() {
    local split="$1" expected_size="$2" expected_sha="$3" min_free_gib="$4"
    local txt="owt_$split.txt" gz="owt_$split.txt.gz"
    local part="$gz.part" tmp="$txt.unpacking"
    local source="$txt.source" hashfile="$txt.sha256"
    local url="$BASE/datasets/stanford-cs336/owt-sample/resolve/$REV/$gz"
    local free_bytes actual

    echo "===== $split ====="
    if [[ -f "$txt" && -f "$source" && -f "$hashfile" ]] &&
       grep -Fxq "revision=$REV" "$source" &&
       grep -Fxq "compressed_sha256=$expected_sha" "$source" &&
       sha256sum --check --status "$hashfile"; then
        echo "Verified existing decoded file: $txt ($(stat -c %s "$txt") bytes)"
        return
    fi
    if [[ -e "$txt" ]]; then
        echo "Existing $txt is not verified by this script. Preserve/move it before retrying." >&2
        return 1
    fi

    free_bytes=$(df -B1 --output=avail . | tail -1 | tr -d ' ')
    if (( free_bytes < min_free_gib * 1073741824 )); then
        echo "Need at least $min_free_gib GiB free before this download/decompression." >&2
        return 1
    fi
    if [[ ! -f "$gz" ]]; then
        # Do not discard partial data on network interruption. Re-run this script.
        if [[ -f "$part" && ! -f "$part.aria2" ]] &&
           [[ "$(stat -c %s "$part")" == "$expected_size" ]] &&
           printf '%s  %s\n' "$expected_sha" "$part" | sha256sum --check --status; then
            echo "Found complete verified partial file."
        elif command -v aria2c >/dev/null; then
            aria2c --continue=true --max-connection-per-server="$CONNECTIONS" \
                --split="$CONNECTIONS" --min-split-size=16M \
                --max-tries=20 --retry-wait=15 --connect-timeout=30 --timeout=60 \
                --file-allocation=none --auto-file-renaming=false --allow-overwrite=false \
                --summary-interval=30 --dir=. --out="$part" "$url"
        else
            if [[ -e "$part.aria2" ]]; then
                echo "aria2 control file exists; use aria2c to resume safely." >&2
                return 1
            fi
            curl --fail --location --continue-at - --retry 12 --retry-all-errors \
                --retry-delay 15 --connect-timeout 30 --output "$part" "$url"
        fi
        actual=$(stat -c %s "$part")
        [[ "$actual" == "$expected_size" ]] || { echo "Size mismatch: $actual vs $expected_size" >&2; return 1; }
        printf '%s  %s\n' "$expected_sha" "$part" | sha256sum --check
        mv -- "$part" "$gz"
    else
        [[ "$(stat -c %s "$gz")" == "$expected_size" ]] || { echo "Existing gzip size mismatch: $gz" >&2; return 1; }
        printf '%s  %s\n' "$expected_sha" "$gz" | sha256sum --check
    fi

    echo "Decompressing (gzip CRC checked during extraction): $gz"
    rm -f -- "$tmp"
    if ! gzip -dc -- "$gz" > "$tmp"; then
        rm -f -- "$tmp"
        echo "Extraction failed. Verified compressed archive retained." >&2
        return 1
    fi
    [[ -s "$tmp" ]] || { echo "Empty decoded file" >&2; return 1; }
    local raw_sha
    raw_sha=$(sha256sum "$tmp" | cut -d' ' -f1)
    mv -- "$tmp" "$txt"
    printf '%s  %s\n' "$raw_sha" "$txt" > "$hashfile"
    {
        printf 'dataset=stanford-cs336/owt-sample\nrevision=%s\n' "$REV"
        printf 'compressed_bytes=%s\ncompressed_sha256=%s\n' "$expected_size" "$expected_sha"
        printf 'decoded_bytes=%s\ndecoded_sha256=%s\n' "$(stat -c %s "$txt")" "$raw_sha"
    } > "$source"
    cat "$source"
}

# Small valid file first: also serves as a network/endpoint check.
download_one valid 111785382 bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80 2
download_one train 4591240837 b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf 22
echo "Both OWT files verified. No corpus files need to be committed."
ls -lh owt_train.txt owt_valid.txt
