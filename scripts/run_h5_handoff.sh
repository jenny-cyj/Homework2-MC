#!/usr/bin/env bash
# Every group reuses its own JVM. Do not start all the Malmo sockets together.
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
d=runs/route4/aim/handoff_h5
python scripts/h5_handoff.py --freeze
workers=()
start_h5_worker() {
    local label=$1 seed
    shift
    for seed in "$@"; do
        [[ -f "$d/$seed/result.json" ]] && continue
        if (( ${#workers[@]} )); then sleep 32; fi
        python -u scripts/h5_handoff.py "$@" >>"$d/$label.log" 2>&1 &
        workers+=("$!")
        break
    done
}
start_h5_worker 1 1566 6321 6108
start_h5_worker 2 193804 6204 6121
start_h5_worker 3 6105 6202 6103
start_h5_worker 4 1041 1745 1650
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
exit "$status"
