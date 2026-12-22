#!/usr/bin/env bash
# Run from the repository root. Freeze before the four workers start.
set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
d=runs/route4/aim/handoff_h4_fixed
python scripts/h4_handoff.py --freeze
# Stagger initial Malmo connections. A completed group needs no Java process.
workers=()
run_h4_group() {
    local label=$1 seed
    shift
    for seed in "$@"; do
        if [[ -f "$d/$seed/result.json" ]]; then
            if [[ ! -f "$d/$seed/feedback.json" ]]; then
                echo "Missing feedback for completed seed $seed. Check the worker log." >&2
                return 1
            fi
            continue
        fi
        if (( ${#workers[@]} )); then
            sleep 45
        fi
        python -u scripts/h4_handoff.py "$@" >>"$d/$label.log" 2>&1 &
        workers+=("$!")
        break
    done
}
run_h4_group 1 1745 1041 1650
run_h4_group 2 193804 6204 6121
run_h4_group 3 6105 6202 6103
run_h4_group 4 1566 6321 6108
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
exit "$status"
