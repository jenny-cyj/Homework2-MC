#!/usr/bin/env bash
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
d=runs/route4/aim/handoff_h51_new
python scripts/h51_handoff.py --freeze
workers=()
for label in 1 2 3 4; do
    if (( label > 1 )); then sleep 32; fi
    python -u scripts/h51_handoff.py >>"$d/$label.log" 2>&1 &
    workers+=("$!")
done
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
exit "$status"
