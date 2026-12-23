#!/usr/bin/env bash
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
run=${1:-hunt_series_v1}
d="runs/route4/nav/$run"
mkdir -p "$d"
pids=()
for worker in 0 1 2 3; do
    if (( worker )); then sleep 16; fi
    python -u scripts/hunt_series.py "$worker" --run "$run" >>"$d/$worker.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
