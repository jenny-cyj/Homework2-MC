#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source scripts/water_env.sh
case "${1:-check}" in
setup)
  python -m scripts.ppo_assets "${2:?Supply the private handoff ZIP or extracted folder}"
  ;;
check)
  python -m scripts.terrain_c --verify-only
  python -m scripts.terrain_c --controller U2
  python -m scripts.check_b_handoff
  ;;
quick|regression)
  out=${2:-"runs/$1_$(date +%Y%m%d_%H%M%S)"}
  if [[ -e "$out" ]]; then echo "Output exists: $out" >&2;exit 1;fi
  lanes=(water lava)
  if [[ "$1" == regression ]];then lanes+=(wood coal);fi
  python -u -m scripts.terrain_compare_b "$out" --lanes "${lanes[@]}"
  echo "Summary in $out/summary.csv"
  ;;
train-check)
  out=${2:-"runs/train_check_$(date +%Y%m%d_%H%M%S)"}
  if [[ -e "$out" ]];then echo "Output exists: $out" >&2;exit 1;fi
  python -m scripts.train_water_ppo "$out/water" --edges --rect --updates 1 --init checkpoints/w2_120.pt --seed 6115
  python -m scripts.train_static_ppo "$out/static" --updates 1 --seed 42
  python -m scripts.train_p5 "$out/visual" --updates 1 --seed 53
  ;;
*) echo "Usage: bash run_b.sh [setup|check|quick|regression|train-check] [asset-source or new-output-path]" >&2;exit 2;;
esac
