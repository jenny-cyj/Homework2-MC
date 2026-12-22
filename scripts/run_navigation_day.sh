#!/usr/bin/env bash
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
run=${1:-day_v1}
d="runs/route4/nav/$run"
mkdir -p "$d"
workers=()
for i in 0 1 2;do
    if (( i )); then sleep 38; fi
    python -u scripts/navigation_day.py "$i" --run "$run" >>"$d/$i.log" 2>&1 &
    workers+=("$!")
done
rc=0
for pid in "${workers[@]}";do wait "$pid" || rc=1;done
exit "$rc"
