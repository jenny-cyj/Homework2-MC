set -eu
source runs/bc_plus/env.sh
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u runs/route4/play.py "$@"
