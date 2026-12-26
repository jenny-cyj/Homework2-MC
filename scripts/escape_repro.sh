#!/usr/bin/env bash
# Run from the project root, in the course MineRL environment.
set -euo pipefail
task=${1:?choose E2, E3, E4 or E5}
mode=${2:?choose train, pilot, dev, hold, recheck or report}
id=${task,,}
case "$task" in
    E2) actor=long113 ;;
    E3) actor=effort17 ;;
    E4) actor=long59 ;;
    E5) actor=long17 ;;
    *) exit 2 ;;
esac
source scripts/water_env.sh
export MC_YOLO_DEVICE=cpu
training=runs/${id}_train
model=$training/$actor/best.torchscript
if [ "$mode" = pilot ]; then
    test "$task" = E5
    python -m scripts.escape_attack_probe runs/e5_pilot
elif [ "$mode" = train ]; then
    if [ "$task" = E5 ]; then
        python - <<'PY'
from pathlib import Path
import json
events=json.loads(Path("runs/e5_pilot/events.json").read_text())
assert sum(bool(r["hits"]) for r in events if 'spider' in r["path"])>=2
assert any(not r["hits"] and "off" in r["path"] for r in events)
PY
    fi
    python -m scripts.train_escape "$training/s17" --task "$task" --seed 17 --updates 5
    for seed in 17 59 113; do
        name=long
        if [ "$task" = E3 ]; then name=effort; fi
        python -m scripts.train_escape "$training/$name$seed" --task "$task" --seed "$seed" --updates 30
    done
elif [ "$mode" = dev ] || [ "$mode" = hold ]; then
    folder=runs/${id}_$mode
    test ! -e "$folder"
    rev=1
    if [ "$task" = E4 ] && [ "$mode" = hold ]; then rev=2; fi
    python -m scripts.escape_scenarios "$folder" "$task" "$mode" --model "$model" --revision "$rev"
    python -m scripts.escape_pool "$folder" --workers "${B_CLIENTS:-2}" --total "${B_LIMIT:-3}" --idle 45
    test "$(find "$folder"/done -name '*.json'|wc -l)" -eq 18
elif [ "$mode" = recheck ]; then
    folder=runs/${id}_hold
    if [ "$task" = E3 ]; then folder=runs/e3_dev; fi
    test ! -e "$folder/stop"
    python -m scripts.escape_recheck "$task"
    python -m scripts.escape_pool "$folder" --workers "${B_CLIENTS:-2}" --total "${B_LIMIT:-3}" --idle 45
elif [ "$mode" = report ]; then
    folder=runs/${id}_view
    batches=("runs/${id}_dev" "runs/${id}_hold")
    if [ "$task" = E5 ] && [ -d runs/e5_shift ]; then batches+=(runs/e5_shift); fi
    python -m scripts.escape_report "$folder" "${batches[@]}" --train "$training"
    python -m scripts.check_escape "${batches[@]}" >"$folder"/audit.json
    python -m scripts.escape_tables "$folder" "${id}_dev"
    python -m scripts.escape_tables "$folder" "${id}_hold"
    if [ "$task" = E5 ] && [ -d runs/e5_shift ]; then python -m scripts.escape_tables "$folder" e5_shift; fi
    python -m scripts.escape_brief "$folder"
    if [ "$task" = E5 ]; then python -m scripts.escape_encounters "$folder"; fi
    python -m scripts.escape_landing runs
else
    exit 2
fi
