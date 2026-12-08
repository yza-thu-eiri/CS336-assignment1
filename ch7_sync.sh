#!/usr/bin/env bash
# Run on A4000 from assignment1-basics. No checkpoints or automatic git push.
set -uo pipefail
ROOT="data/experiments/lm/overnight_ch7_20261208"
if [ "$#" -gt 0 ]; then ROOT="$1"; fi
REMOTE="a6000"
REMOTE_REPO="~/src/work/CS336/assignment1-basics"
mkdir -p "$ROOT"
sync_logs() {
    rsync -az --timeout=60 \
        -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
        --include='*/' \
        --include='*.json' --include='*.csv' --include='*.log' \
        --include='*.txt' --include='*.py' --include='DONE' \
        --exclude='*' \
        "$REMOTE:$REMOTE_REPO/$ROOT/" "$ROOT/"
}
while true; do
    date -Is
    if sync_logs; then
        if ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" \
            "test -f $REMOTE_REPO/$ROOT/DONE"
        then
            if sync_logs; then
                echo "FINAL SYNC COMPLETED"
                exit 0
            fi
        fi
    else
        echo "SYNC FAILED; will retry"
    fi
    sleep 120
done
