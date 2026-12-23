#!/bin/sh
# Index committed batches while the current acquisition continues, then extend its queue.
set -u
cd "$(dirname "$0")/.." || exit 1
python=.venv/bin/python
cfg=configs/scale.yaml
run=runs/scale-v1
previous_pid=${1:-}
target=246483

refresh() {
    "$python" scripts/16_database.py --config "$cfg" >> "$run/16-database.log" 2>&1
}
if [ -n "$previous_pid" ]; then
    while kill -0 "$previous_pid" 2>/dev/null; do
        refresh || printf 'Database refresh failed; will retry.\n' >&2
        sleep 300
    done
fi

"$python" scripts/09_acquire_scale.py --config "$cfg" --train-limit "$target" \
    --include-remaining-validation --retry-failed >> "$run/09-acquire-all-development.log" 2>&1 &
download_pid=$!
trap 'kill "$download_pid" 2>/dev/null; exit 1' INT TERM
while kill -0 "$download_pid" 2>/dev/null; do
    refresh || printf 'Database refresh failed; will retry.\n' >&2
    sleep 300
done
wait "$download_pid"
result=$?
refresh || result=1
"$python" scripts/14_scale_report.py --config "$cfg" || result=1
exit "$result"
