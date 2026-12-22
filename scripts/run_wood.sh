#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source runs/bc_plus/env.sh
d=runs/route4/yolo_trial
export YOLO_CONFIG_DIR="$PWD/$d/config" YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTORCH_NVML_BASED_CUDA_CHECK=1 CUDA_VISIBLE_DEVICES=-1
exec "$d/env/bin/python" -u runs/route4/play.py "$@"
