#!/usr/bin/env bash
# Run after sourcing scripts/water_env.sh. Record a new, immutable experiment.
set -euo pipefail
root=${1:?usage: bash scripts/search_campaign.sh RUN_DIR [CLIENTS] [VARIANT]}
clients=${2:-3}
variant=${3:-2}
[[ "$clients" =~ ^[1-9][0-9]*$ && "$variant" =~ ^[0-9]+$ ]]
if [[ -e "$root" ]]; then echo "Choose a new output directory" >&2; exit 1; fi
mkdir -p "$root"/{episodes,queue,log}
sha256sum mc_rl/*.py scripts/search_{course,trial,jobs,natural}.py weights/{prey,trunk}.torchscript > "$root/manifest"
cp mc_rl/search_memory.py "$root/log/frozen.py"
python -m scripts.search_jobs "$root" hold "$variant" --lanes crown slope near grove rear ore cow bank
if [[ "${SEARCH_QUEUE_ONLY:-0}" == 1 ]]; then exit 0; fi
workers=()
cleanup() {
    touch "$root/stop"
    for pid in "${workers[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for ((i=1;i<=clients;i++));do
    python -u -m scripts.search_course "$root" "$i" >"$root/log/client$i" 2>&1 &
    workers+=("$!")
done
while compgen -G "$root/queue/*.json" >/dev/null || compgen -G "$root/worker*.job" >/dev/null;do
    for pid in "${workers[@]}";do
        if ! kill -0 "$pid" 2>/dev/null;then echo "Client exited early. Check $root/log" >&2;exit 1;fi
    done
    sleep 4
done
touch "$root/stop"
for pid in "${workers[@]}";do wait "$pid";done
trap - EXIT
sha256sum --check --quiet "$root/manifest"
python -m scripts.report_search "$root"
if compgen -G "$root/log/*.failed" >/dev/null;then echo "Incomplete. Check $root/log" >&2;exit 1;fi
