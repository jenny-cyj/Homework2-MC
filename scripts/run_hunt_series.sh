#!/usr/bin/env bash
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
run=${1:-hunt_series_v1}
d="runs/route4/nav/$run"
mkdir -p "$d"
run_hunt_worker() {
    local worker=$1 attempt log
    for attempt in 1 2 3 4; do
        log=$(mktemp "$d/$worker.XXXXXX.log")
        if python -u scripts/hunt_series.py "$worker" --run "$run" >"$log" 2>&1; then
            return 0
        fi
        # A failed render check occurs before the first policy decision.
        # Completed trials, including timeouts, are never repeated.
        if ! grep -q '^RuntimeError: .*sky-only observation at reset' "$log"; then
            tail -n 12 "$log" >&2
            return 1
        fi
    done
    echo "Worker $worker could not load the platform. See $log" >&2
    return 1
}
pids=()
for worker in 0 1 2 3; do
    if (( worker )); then sleep 16; fi
    run_hunt_worker "$worker" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
