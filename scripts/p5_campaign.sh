#!/usr/bin/env bash
# Reproduce the held-out comparison using a separate directory.
set -eo pipefail
source scripts/water_env.sh
root=${1:?usage: bash scripts/p5_campaign.sh RUN_DIR [TORCHSCRIPT]}
actor=${2:-weights/visual_navigation_p5.torchscript}
test -r "$actor"
if [[ -e "$root" ]]; then echo "Use an empty new directory" >&2; exit 1; fi
mkdir -p "$root"/{queue,log,episodes,scouts,models,freeze}
cp "$actor" "$root/models/v2rgb.pt"
python -m scripts.p5_jobs "$root" test scripts/p5_layouts/test.json v2rgb,u2,rule,p3 "${P5_FIRST_NAV:-}"
python -m scripts.p5_jobs "$root" stress scripts/p5_layouts/stress.json v2rgb,rule "${P5_FIRST_NAV:-}"
python -m scripts.p5_jobs "$root" confirm scripts/p5_layouts/confirm.json v2rgb,rule "${P5_CONFIRM_NAV:-}"
python -m scripts.p5_jobs "$root" canopy scripts/p5_layouts/canopy.json v2rgb,rule "${P5_CANOPY_NAV:-}"
python -m scripts.p5_jobs "$root" extra scripts/p5_layouts/extra.json v2rgb,rule "${P5_CANOPY_NAV:-}"
python -m scripts.p5_jobs "$root" brake scripts/p5_layouts/brake.json v2rgb,rule "${P5_BRAKE_NAV:-}"
python -m scripts.p5_jobs "$root" cliff scripts/p5_layouts/cliff.json v2rgb,rule "${P5_BRAKE_NAV:-}"
if [[ "${P5_QUEUE_ONLY:-0}" == 1 ]]; then exit 0; fi
pids=()
cleanup(){
    touch "$root/stop"
    for pid in "${pids[@]}"; do wait "$pid" || true; done
}
trap cleanup EXIT
for i in 1 2 3; do
    python -u -m scripts.p5_course "$root" "$i" > "$root/log/$i.log" 2>&1 &
    pids+=("$!")
done
python -u -m scripts.p5_watch "$root"
touch "$root/stop"
python -m scripts.check_p5 "$root" test stress confirm canopy extra brake cliff
python -m scripts.report_p5 "$root" v2rgb
