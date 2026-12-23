#!/bin/sh
# Resume the fixed DR9 queue and publish progress and curve checkpoints.
set -u
cd "$(dirname "$0")/.." || exit 1
python=.venv/bin/python
cfg=configs/scale.yaml
run=runs/scale-v1
previous_pid=${1:-}
target=${2:-246483}
mkdir -p "$run"
(
    if [ -n "$previous_pid" ]; then
        while kill -0 "$previous_pid" 2>/dev/null; do sleep 30; done
    fi
    exec "$python" scripts/09_acquire_scale.py --config "$cfg" --train-limit "$target" --retry-failed
) >> "$run/09-acquire-full.log" 2>&1 &
acquisition_pid=$!
trap 'kill "$acquisition_pid" 2>/dev/null' INT TERM
for n in 1024 2048 4096 8192 16384 32768 65536 131072 246483; do
    if [ "$n" -gt "$target" ]; then break; fi
    threshold=$n
    if [ -f "$run/pilot_reused.parquet" ]; then threshold=$((n - 230)); fi
    while kill -0 "$acquisition_pid" 2>/dev/null; do
        acquired=$(awk -F '"train_ok": ' '{if (NF>1) {split($2,a,","); sum+=a[1]}} END {print sum+0}' "$run/acquisition.jsonl")
        if [ "$acquired" -ge "$threshold" ]; then break; fi
        sleep 60
    done
    if [ "$n" -le 8192 ]; then
        "$python" scripts/11_learning_curves.py --config "$cfg" --mode image --min-size "$n" --max-size "$n" --neural --append > "$run/11-image-$n.log" 2>&1
    else
        "$python" scripts/11_learning_curves.py --config "$cfg" --mode image --min-size "$threshold" --max-size "$n" --append > "$run/11-image-$n.log" 2>&1
    fi
    "$python" scripts/14_scale_report.py --config "$cfg"
done
wait "$acquisition_pid"
result=$?
"$python" scripts/14_scale_report.py --config "$cfg"
exit "$result"
