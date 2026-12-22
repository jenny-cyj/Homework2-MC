#!/bin/bash
set -e
d=runs/route4/p0/terrain_study
bash scripts/run_wood.sh control_day_terrain 4 survive_day 193502 193503 193510 193505 > "$d/regression.log" 2>&1
bash scripts/run_wood.sh control_day_guard,control_day_terrain 4 survive_day 193601 193602 193603 193604 > "$d/new.log" 2>&1
