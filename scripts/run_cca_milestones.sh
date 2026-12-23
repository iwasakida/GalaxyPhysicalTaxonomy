#!/bin/sh
# Wait for the existing local training supervisor to publish completed image sizes.
set -eu
cd "$(dirname "$0")/.."
python=.venv/bin/python
cfg=configs/scale.yaml
run=runs/scale-v1
supervisor=$(cat "$run/scale-supervisor.pid")
for n in 2048 4096; do
    while ! awk -F, -v n="$n" '$1 == "E_cca_residual" && $6 == n {found=1} END {exit !found}' "$run/curves_image/metrics.csv"; do
        if ! kill -0 "$supervisor" 2>/dev/null; then
            printf 'Training supervisor stopped before the %s-pair comparison.\n' "$n" >&2
            exit 1
        fi
        sleep 30
    done
    path="$run/manga_pixel_curve/n$n/manga_pixel_predictions.parquet"
    if [ ! -s "$path" ]; then
        "$python" scripts/13_manga_pixel_validation.py --config "$cfg" --training-size "$n" --fixed-cohort > "$run/13-manga-pixels-$n.log" 2>&1
    fi
    "$python" scripts/15_cca_size_comparison.py --config "$cfg"
    "$python" scripts/14_scale_report.py --config "$cfg"
done
